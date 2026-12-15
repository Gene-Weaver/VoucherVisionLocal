// VVL tab: choose models, enrichment and a prompt, process images, view results.
// Modeled on the VoucherVisionGO page; model lists come from GET /v1/models.

import { api, ApiError, describeError, inlineError, plainError, toast, toastError } from '../api.js';
import {
    el, icon, infoTip, clear, replace, stateBox, prefs, openModal, copyText, downloadBlob, downloadText,
    base64ToBlob, externalLink, fmtBytes, fmtClock,
} from '../dom.js';
import { on, emit, feature, featureNote, loadSettings, updateCachedSettings, gotoTab, plainReason } from '../state.js';
import { tabStrip, modeToggle } from '../widgets.js';
import { parseCsv } from '../lib/csv.js';
import { createMap } from '../lib/leaflet-map.js';
import { mountGenSettings } from './gen_settings.js';
import {
    OUTPUT_TYPES, canPickFolders, folderPreview, loadOutput, openFolderButton, pickFolder,
} from '../output_folder.js';

// A local model can take minutes (the first request also loads it), and a PDF
// has many pages, so processing requests are never cut off by a timer here.
const NO_TIMEOUT = 0;
const BATCH_PARALLEL_MAX = 32;   // the most model calls a batch asks for at once
const BATCH_UPLOADS = 4;         // images handed to the server at the same time
const ENGINE_POLL_MS = 1000;
const HISTORY_LIMIT = 50;
const MAX_OCR_ENGINES = 4;
const URL_NAMES_PER_REQUEST = 5000; // the most URLs POST /v1/url-names takes at once
const IMAGE_NAME_RE = /\.(jpe?g|png|tiff?|webp|bmp|gif|heic|heif)$/i;
const BASE64_RE = /^[A-Za-z0-9+/=\s]+$/;
const EXAMPLE_URLS = [
    ['Jouvea pilosa', 'https://quod.lib.umich.edu/cgi/i/image/api/image/herb00ic:1122841:MICH-V-1122841/full/res:0/0/native.jpg'],
    ['Quercus oxyodon', 'https://medialib.naturalis.nl/file/id/L.3800382/format/large'],
    ['Liriodendron tulipifera', 'https://quod.lib.umich.edu/cgi/i/image/api/image/herb00ic:1500329:MICH-V-1500329/full/res:0/0/native.jpg'],
];

function step(number, title, ...body) {
    const actions = el('div', { class: 'step-header-actions' });
    const node = el('section', { class: 'step-container', 'aria-label': title },
        el('div', { class: 'step-header' }, el('span', { class: 'step-number', 'aria-hidden': 'true' }, number), el('h3', null, title), actions),
        body);
    return { node, actions };
}

function isHttpUrl(text) {
    try {
        const u = new URL(text);
        return u.protocol === 'https:' || u.protocol === 'http:';
    } catch (_) {
        return false;
    }
}

function stem(name) {
    const base = String(name || 'result').split(/[\\/]/).pop();
    const dot = base.lastIndexOf('.');
    return (dot > 0 ? base.slice(0, dot) : base) || 'result';
}

/**
 * File names for image URLs, as a Map of url -> name. The names come from the
 * server's URL name parser (POST /v1/url-names), the same one the downloader
 * uses; a name is never worked out from a URL in this page. One request covers
 * a whole list.
 */
async function namesForUrls(urls) {
    const names = new Map();
    for (let i = 0; i < urls.length; i += URL_NAMES_PER_REQUEST) {
        const res = await api.post('/v1/url-names', { urls: urls.slice(i, i + URL_NAMES_PER_REQUEST) }, { timeoutMs: 30000 });
        for (const n of (res && Array.isArray(res.names) ? res.names : [])) {
            if (n && typeof n.url === 'string' && typeof n.name === 'string' && n.name) names.set(n.url, n.name);
        }
    }
    return names;
}

function hasRecord(data) {
    return Boolean(data && data.formatted_json && typeof data.formatted_json === 'object' && Object.keys(data.formatted_json).length);
}

function coordsOf(data) {
    if (!hasRecord(data)) return null;
    const lat = parseFloat(data.formatted_json.decimalLatitude);
    const lon = parseFloat(data.formatted_json.decimalLongitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
    return { lat, lon };
}

export async function mount(panel) {
    // ------------------------------------------------------------ state
    let selectable = { ocr: [], parse: [] };
    let apiProviders = [];          // GET /v1/models -> api.providers (for the [API] groups)
    let installState = new Map();   // local model id -> install_state (from GET /v1/models local.families)
    let selection = { ocr: [], parse: null };
    let prompts = [];
    let promptName = prefs.get('prompt', null);
    let busy = false;
    let engineParallel = null;   // how many images the local engines work on at once
    let enginePlan = null;       // GET /v1/engine -> plan (mode, staged, concurrency)
    let localLabels = new Map(); // local model id -> label
    const sliders = [];          // batch concurrency controls
    const history = [];
    const runButtons = [];

    function setBusy(value) {
        busy = value;
        for (const b of runButtons) b.disabled = value;
    }
    // The desktop shell asks before restarting for an update while images are being processed.
    if (window.vvlUi) window.vvlUi.batchRunning = () => busy;
    window.addEventListener('beforeunload', (ev) => {
        if (busy) {
            ev.preventDefault();
            ev.returnValue = '';
        }
    });

    function runButton(label, handler) {
        const b = el('button', { type: 'button', class: 'button', onclick: handler }, label);
        runButtons.push(b);
        return b;
    }

    // ------------------------------------------------------------ step 1: models
    const pickers = {
        ocr: { title: 'OCR', tip: 'Reads text from specimen images (up to 4 models).', input: 'checkbox', list: el('div', { class: 'model-list' }) },
        parse: { title: 'Parsing', tip: 'Extracts structured fields from the OCR text.', input: 'radio', list: el('div', { class: 'model-list' }) },
    };
    for (const p of Object.values(pickers)) {
        // The models chosen now, shown at the right of the card title (easy to spot two OCR models).
        p.chosen = el('span', { class: 'picker-chosen', 'aria-live': 'polite' });
        p.card = el('div', { class: 'settings-card' },
            el('h3', { class: 'picker-title' },
                el('span', { class: 'picker-title-main' }, p.title, infoTip(p.tip, 'start')),
                p.chosen),
            p.list);
    }
    // Per-step model settings (reasoning, output length, ...) under each card's model list.
    const genSettings = mountGenSettings({ ocr: pickers.ocr.card, parse: pickers.parse.card });
    const ocrOnly = modeToggle({ id: 'ocrOnly', label: 'OCR only', tip: 'Transcribe text only; skip field parsing.' });
    const notebookMode = modeToggle({ id: 'notebookMode', label: 'Notebook mode', tip: 'Output Markdown directly without cropping labels.' });
    const skipCollage = modeToggle({ id: 'skipLabelCollage', label: 'Skip label crop', tip: 'Send the full image instead of cropping labels first.' });
    const modelWarning = el('div', { class: 'model-warning', 'aria-live': 'polite' });
    const step1 = step(1, 'Models',
        el('div', { class: 'ocr-llm-row' }, pickers.ocr.card, pickers.parse.card),
        modelWarning,
        el('div', { class: 'mode-toggles' }, ocrOnly.node, notebookMode.node, skipCollage.node));
    // Show the two model lists at full height (no scrolling inside them), or at the usual fixed height.
    const expandLists = el('button', { type: 'button', class: 'button-secondary button-small list-expand', 'aria-pressed': 'false' }, icon('chevronDown', { size: 14 }));
    function setListsExpanded(on) {
        step1.node.classList.toggle('lists-expanded', on);
        expandLists.setAttribute('aria-pressed', String(on));
        const label = on ? 'Collapse lists' : 'Expand lists';
        expandLists.title = label;
        expandLists.setAttribute('aria-label', label);
    }
    expandLists.addEventListener('click', () => {
        const on = expandLists.getAttribute('aria-pressed') !== 'true';
        prefs.set('modelListsExpanded', on);
        setListsExpanded(on);
    });
    setListsExpanded(Boolean(prefs.get('modelListsExpanded', false)));
    step1.actions.appendChild(expandLists);
    step1.actions.appendChild(el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => gotoTab('models') },
        icon('download', { size: 14 }), 'Get models'));

    const isLocal = (id) => typeof id === 'string' && id.startsWith('local:');
    const needsParse = () => !ocrOnly.input.checked && !notebookMode.input.checked;

    /** The local models this run would use: {ocr: [ids], parse: id | null, all: [distinct ids]}. */
    function localModelsInUse() {
        const ocr = selection.ocr.filter(isLocal);
        const parse = needsParse() && isLocal(selection.parse) ? selection.parse : null;
        return { ocr, parse, all: [...new Set([...ocr, ...(parse ? [parse] : [])])] };
    }

    function updateModelWarning() {
        const used = localModelsInUse();
        // Only worth saying when the chosen models cannot be loaded together.
        const takeTurns = used.all.length > 1 && enginePlan && enginePlan.mode === 'exclusive';
        replace(modelWarning, takeTurns
            ? el('div', { class: 'notice notice-warn' }, icon('alert', { size: 18 }),
                el('span', null, 'Models will load one at a time.',
                    infoTip('Not enough GPU memory to keep both loaded. Batches run all OCR first, then parsing.')))
            : null);
    }

    /** The cloud provider in use with the lowest "requests at a time" setting (1 to 32): {limit, label}; else null. */
    function hostedCap() {
        const ids = [...selection.ocr, ...(needsParse() && selection.parse ? [selection.parse] : [])];
        let cap = null;
        for (const provider of apiProviders) {
            if (!ids.some((id) => typeof id === 'string' && id.startsWith(`api:${provider.id}:`))) continue;
            const n = Number(provider.concurrency);
            const limit = Number.isInteger(n) && n > 0 ? n : 32;
            if (!cap || limit < cap.limit) cap = { limit, label: provider.label };
        }
        return cap;
    }
    function openRouterLimit() {
        const cap = hostedCap();
        return cap ? cap.limit : null;
    }

    /** Batch runs should not start more requests at once than the local engine has slots, or than the cloud provider in use is set to run. */
    function applyConcurrencyLimit() {
        const local = localModelsInUse().all.length > 0;
        const hosted = openRouterLimit();
        const limits = [];
        if (local && Number.isFinite(engineParallel)) limits.push(engineParallel);
        if (hosted) limits.push(hosted);
        const cap = limits.length ? Math.min(...limits) : null;
        const modeKey = `${local ? 'L' : ''}${hosted ? 'O' : ''}`;
        for (const item of sliders) {
            const limited = cap !== null;
            if (item.modeKey !== undefined && item.modeKey !== modeKey) {
                item.touched = false;
            }
            item.modeKey = modeKey;
            if (limited && Number(item.slider.value) > cap && !item.touchedByCap) {
                item.touched = false;
            }
            if (limited && !item.touched && Number(item.slider.value) !== cap) {
                item.slider.value = String(Math.max(1, Math.min(Number(item.slider.max), cap)));
                item.value.textContent = item.slider.value;
            } else if (!limited && !item.touched) {
                item.slider.value = String(Math.min(BATCH_PARALLEL_MAX, prefs.get('concurrency', 4)));
                item.value.textContent = item.slider.value;
            }
            const over = limited && Number(item.slider.value) > cap;
            item.note.hidden = !limited;
            if (limited) {
                const who = hosted && cap === hosted ? `${hostedCap().label} limit: ${cap}` : `Engine limit: ${cap}`;
                replace(item.note, who, infoTip(over ? 'Extra requests wait automatically.' : 'Maximum concurrent requests for the current model. Label collages are built ahead automatically, as fast as this computer allows.'));
            } else {
                clear(item.note);
            }
        }
    }

    function selectionChanged() {
        updateModelWarning();
        applyConcurrencyLimit();
    }
    for (const toggle of [ocrOnly, notebookMode]) toggle.input.addEventListener('change', selectionChanged);

    async function loadEngineInfo() {
        try {
            const engine = await api.get('/v1/engine', { timeoutMs: 30000 });
            enginePlan = engine && engine.plan ? engine.plan : null;
            const parallel = enginePlan && Number(enginePlan.concurrency);
            engineParallel = Number.isInteger(parallel) && parallel > 0 ? parallel : null;
        } catch (_) {
            enginePlan = null;
            engineParallel = null; // unknown: leave the batch controls alone
        }
        updateModelWarning();
        applyConcurrencyLimit();
        return enginePlan;
    }

    function entry(role, id) {
        return selectable[role].find((e) => e.model_id === id) || null;
    }

    // One save at a time, always of the latest choice: two saves on their way
    // together could reach the server in either order and leave the older one saved.
    let saving = false;
    let saveAgain = false;
    async function saveSelection() {
        if (!selection.ocr.length || !selection.parse) return;
        if (saving) {
            saveAgain = true;
            return;
        }
        saving = true;
        try {
            do {
                saveAgain = false;
                try {
                    const res = await api.put('/v1/selection', { ocr: selection.ocr, parse: selection.parse });
                    // The answer must not undo a newer choice made while it was on its way.
                    if (!saveAgain && res && res.selection) selection = { ocr: [...res.selection.ocr], parse: res.selection.parse };
                } catch (err) {
                    if (!saveAgain) toastError(err, 'The model choice was not saved');
                }
            } while (saveAgain && selection.ocr.length && selection.parse);
        } finally {
            saving = false;
        }
        emit('selection-changed', { ocr: [...selection.ocr], parse: selection.parse });
        loadEngineInfo();   // the engine layout follows the saved selection
        genSettings.refresh();
    }

    // The demo engine stays in the code (and the API) but is not offered in the pickers.
    const SHOW_DEMO = false;
    // Groups for API providers that cannot run yet (kept in the code, not shown).
    const SHOW_UNAVAILABLE_API = false;
    const familyOpen = new Map();   // `${role}:${family}` -> open, kept across re-renders

    /** Selectable entries the pickers show: local models only once downloaded; the demo engine only with SHOW_DEMO. */
    function visible(role) {
        return selectable[role].filter((e) => (SHOW_DEMO || e.group !== 'Demo')
            && (e.group !== 'Local' || installState.get(e.model_id) === 'installed'));
    }

    /** Entries grouped by model family: the primary family first, then the list order; API providers last. */
    function familiesFor(role) {
        const families = [];
        for (const item of visible(role)) {
            const id = item.family_id || item.provider_label || item.group;
            let f = families.find((x) => x.id === id);
            if (!f) {
                families.push(f = {
                    id, label: item.family_label || item.provider_label || item.group, api: item.group === 'API',
                    demo: item.group === 'Demo', color: item.family_color || null, primary: Boolean(item.family_primary), items: [],
                });
            }
            f.items.push(item);
        }
        // API providers whose model list is not loaded yet still get a (closed) group.
        for (const provider of SHOW_UNAVAILABLE_API ? apiProviders : []) {
            if (!families.some((f) => f.id === provider.id)) {
                families.push({ id: provider.id, label: provider.label, api: true, demo: false, color: provider.brand_color || null,
                    primary: false, items: [], configured: Boolean(provider.configured),
                    reason: plainReason(provider.unavailable_reason) || null });
            }
        }
        const rank = (f) => (f.demo ? 0 : f.primary ? 1 : f.api ? 3 : 2);
        // A family is shown only when it has a model to offer: a downloaded local model,
        // or an API model that can run.
        const offered = families.filter((f) => f.items.length && (!f.api || SHOW_UNAVAILABLE_API || f.items.some((i) => i.runnable)));
        return offered.map((f, i) => ({ f, i })).sort((x, y) => rank(x.f) - rank(y.f) || x.i - y.i).map((x) => x.f);
    }

    /** Short names of the chosen models, for the card title. An OCR name can be clicked to deselect that model. */
    function renderChosen(role) {
        const ids = role === 'ocr' ? selection.ocr : (selection.parse ? [selection.parse] : []);
        const short = (id) => {
            const item = entry(role, id);
            const label = item ? item.label : id.split(':').pop();
            return label.includes(': ') ? label.split(': ').slice(1).join(': ') : label;   // drop an owner prefix
        };
        const p = pickers[role];
        p.chosen.classList.toggle('is-many', ids.length > 1);
        p.chosen.title = '';
        if (!ids.length) {
            replace(p.chosen, 'None');
            return;
        }
        // Parsing has exactly one model, so there is nothing to deselect there.
        const removable = role === 'ocr' && ids.length > 1;
        replace(p.chosen, ids.map((id, i) => [i ? ', ' : null, removable
            ? el('button', { type: 'button', class: 'picker-chosen-name', title: `Remove ${short(id)}`, 'aria-label': `Remove ${short(id)}`,
                onclick: () => {
                    selection.ocr = selection.ocr.filter((x) => x !== id);
                    selectionChanged();
                    saveSelection();
                    renderPicker('ocr');
                } }, short(id))
            : el('span', role === 'ocr' ? { title: 'At least one OCR model must stay selected.' } : null, short(id))]));
    }

    function renderPicker(role) {
        const p = pickers[role];
        renderChosen(role);
        clear(p.list);
        const families = familiesFor(role);
        if (!families.length) {
            p.list.appendChild(stateBox('empty', 'No models yet', 'Click Get models to add one.', { compact: true }));
            return;
        }
        const isChecked = (item) => (role === 'ocr' ? selection.ocr.includes(item.model_id) : selection.parse === item.model_id);
        for (const f of families) {
            const key = `${role}:${f.id}`;
            const open = familyOpen.has(key) ? familyOpen.get(key) : f.primary || f.demo;
            const reasons = new Set(f.items.filter((i) => !i.runnable).map((i) => plainReason(i.unavailable_reason) || 'Unavailable'));
            // One reason for every unavailable model in the family is said once, not on each line.
            const common = reasons.size === 1 ? [...reasons][0] : null;
            const ready = f.items.filter((i) => i.runnable);
            const chosen = f.items.filter((i) => isChecked(i) && i.runnable);
            const summaryNote = chosen.length
                ? chosen.map((i) => i.label).join(', ')
                : (ready.length ? `${ready.length} ready` : (f.reason || common || 'Unavailable'));
            const details = el('details', { class: ['model-family', f.api ? 'is-api' : ''], open,
                ontoggle: () => familyOpen.set(key, details.open) },
            el('summary', { class: 'model-family-summary' },
                el('span', { class: 'model-family-name' }, f.api ? `${f.label} · Cloud` : f.label),
                el('span', { class: ['model-family-note', chosen.length ? 'is-selected' : ''] }, summaryNote)));
            // Set through the style object: the page's security policy refuses style="" attributes.
            if (f.color && /^#[0-9a-fA-F]{6}$/.test(f.color)) details.style.setProperty('--family-color', f.color);
            const box = el('div', { class: 'model-family-body', role: 'group', 'aria-label': `${f.label} models` });
            if (!f.items.length) {
                // The summary line already gives the reason; say what the user can do instead.
                box.appendChild(el('div', { class: 'model-group-note' }, f.api && !f.configured
                    ? 'Add a key for this provider on the Keys tab to see its models here.'
                    : 'Its models will be listed here.'));
            }
            // Models that can run come first, so they are not buried under the ones that cannot.
            const ordered = [...ready, ...f.items.filter((i) => !i.runnable)];
            let noted = false;
            for (const item of ordered) {
                if (!item.runnable && common && !noted) {
                    noted = true;
                    box.appendChild(el('div', { class: 'model-group-note' }, common));
                }
                const input = el('input', {
                    type: p.input, name: role === 'ocr' ? 'engines' : 'llm_model', value: item.model_id,
                    checked: isChecked(item) && item.runnable, disabled: !item.runnable,
                    onchange: () => {
                        if (role === 'ocr') {
                            if (input.checked && p.list.querySelectorAll('input:checked').length > MAX_OCR_ENGINES) {
                                input.checked = false;
                                toast(`Choose at most ${MAX_OCR_ENGINES} OCR engines.`, 'warning');
                                return;
                            }
                            selection.ocr = [...p.list.querySelectorAll('input:checked')].map((n) => n.value);
                            if (!selection.ocr.length) toast('Choose at least one OCR engine.', 'warning');
                        } else {
                            selection.parse = input.value;
                        }
                        selectionChanged();
                        saveSelection();
                        // Refresh the "Selected:" lines, keeping keyboard focus on this choice.
                        const value = input.value;
                        renderPicker(role);
                        const again = [...p.list.querySelectorAll('input')].find((n) => n.value === value);
                        if (again && document.activeElement !== again) again.focus({ preventScroll: true });
                    },
                });
                const reason = item.runnable ? null : (plainReason(item.unavailable_reason) || 'Not available');
                box.appendChild(el('label', { class: ['model-option', item.runnable ? '' : 'is-disabled'], title: reason },
                    input,
                    el('span', null, item.label),
                    reason && !common ? el('span', { class: 'model-option-reason' }, reason) : null));
            }
            details.appendChild(box);
            p.list.appendChild(details);
        }
    }

    async function loadModels() {
        for (const p of Object.values(pickers)) replace(p.list, stateBox('loading', 'Loading models…', null, { compact: true }));
        try {
            const data = await api.get('/v1/models');
            selectable = {
                ocr: (data.selectable && data.selectable.ocr) || [],
                parse: (data.selectable && data.selectable.parse) || [],
            };
            apiProviders = (data.api && Array.isArray(data.api.providers)) ? data.api.providers : [];
            installState = new Map(((data.local && data.local.families) || [])
                .flatMap((f) => (f.builds || []).map((b) => [b.model_id || `local:${b.id}`, b.install_state])));
            const sel = data.selection || {};
            const visRunnable = (role, id) => visible(role).some((e) => e.model_id === id && e.runnable);
            const savedOcr = Array.isArray(sel.ocr) ? sel.ocr : [];
            const savedParse = sel.parse || null;
            selection = {
                ocr: savedOcr.filter((id) => visRunnable('ocr', id)),
                parse: visRunnable('parse', savedParse) ? savedParse : null,
            };
            // With nothing usable saved (including hidden demo:mock once real models exist),
            // start from the first visible model that can run, primary family first.
            const firstRunnable = (role) => {
                const shown = familiesFor(role).flatMap((f) => f.items).filter((e) => e.runnable);
                return shown[0] ? shown[0].model_id : null;
            };
            if (!selection.ocr.length) selection.ocr = [firstRunnable('ocr')].filter(Boolean);
            if (!selection.parse) selection.parse = firstRunnable('parse');
            const changed = selection.ocr.length && selection.parse
                && (selection.parse !== savedParse || selection.ocr.join(',') !== savedOcr.join(','));
            localLabels = new Map([...selectable.ocr, ...selectable.parse].filter((e) => isLocal(e.model_id)).map((e) => [e.model_id, e.label]));
            renderPicker('ocr');
            renderPicker('parse');
            selectionChanged();
            if (changed) saveSelection();
            else genSettings.refresh();
        } catch (err) {
            selectable = { ocr: [], parse: [] };
            selection = { ocr: [], parse: null };
            inlineError(pickers.ocr.list, err, { title: 'The model list could not be loaded', retry: loadModels, compact: true });
            clear(pickers.parse.list);
        }
    }

    // ------------------------------------------------------------ step 2: enrichment
    const wfoBox = el('input', { type: 'checkbox', id: 'includeWfo' });
    const elevBox = el('input', { type: 'checkbox', id: 'includeCop90' });
    const wfoNote = el('p', { class: 'option-note', id: 'includeWfoNote', hidden: true });
    const elevNote = el('p', { class: 'option-note', id: 'includeCop90Note', hidden: true });
    const wfoCard = el('div', { class: 'option-card' },
        el('h4', null, 'World Flora Online', infoTip('Validates species names against World Flora Online.')),
        el('label', { for: 'includeWfo' }, wfoBox, 'Include WFO validation'), wfoNote);
    const elevCard = el('div', { class: 'option-card' },
        el('h4', null, 'Copernicus GLO-90 Elevation', infoTip('Estimates elevation from coordinates using Copernicus GLO-90.')),
        el('label', { for: 'includeCop90' }, elevBox, 'Derive elevation from coordinates'), elevNote);
    const enrichStatus = el('div');
    const step2 = step(2, 'Enrichment', el('div', { class: 'options-row' }, wfoCard, elevCard), enrichStatus);
    // World Flora Online is looked up in the local database (GET /v1/wfo), never through VoucherVisionGO.
    const wfoSource = 'local';
    const WFO_MISSING_NOTE = 'Download the World Flora Online database on the Setup page to use this.';

    function setupEnrichmentToggle(box, card, note, featureName) {
        return applyEnrichmentToggle(box, card, note, feature(featureName), featureNote(featureName));
    }

    function applyEnrichmentToggle(box, card, note, enabled, reason) {
        box.disabled = !enabled;
        card.classList.toggle('is-disabled', !enabled);
        const text = enabled ? null : (reason || 'Not available');
        note.hidden = !text;
        note.textContent = text || '';
        if (text) box.setAttribute('aria-describedby', note.id);
        if (!enabled) box.checked = false;
        return enabled;
    }

    async function saveEnrichment(patch) {
        try {
            const saved = await api.put('/v1/settings', { enrichment: patch });
            if (saved) {
                const { warnings, ...settings } = saved;
                updateCachedSettings(settings);
            }
        } catch (err) {
            toastError(err, 'The enrichment setting was not saved');
        }
    }

    async function loadEnrichment() {
        clear(enrichStatus);
        // Asked fresh each time: the database can finish downloading, or be removed, while the app is open.
        let wfoOn = feature('enrichment_wfo');
        let wfoReason = featureNote('enrichment_wfo') || WFO_MISSING_NOTE;
        try {
            const wfo = await api.get('/v1/wfo', { timeoutMs: 15000 });
            wfoOn = Boolean(wfo && wfo.usable);
            if (wfo && wfo.state === 'downloading') wfoReason = 'The World Flora Online database is downloading (see the Setup page).';
            else if (wfo && wfo.state === 'installed' && !wfo.usable) wfoReason = 'The World Flora Online database could not be opened (see the Setup page).';
            else wfoReason = WFO_MISSING_NOTE;
        } catch (err) { /* keep what GET /v1/app said at start */ }
        applyEnrichmentToggle(wfoBox, wfoCard, wfoNote, wfoOn, wfoReason);
        const elevOn = setupEnrichmentToggle(elevBox, elevCard, elevNote, 'enrichment_elevation');
        if (elevOn) elevBox.checked = true;
        try {
            const settings = await loadSettings();
            const enr = (settings && settings.enrichment) || {};
            if (wfoOn) wfoBox.checked = Boolean(enr.wfo_source && enr.wfo_source !== 'off');
            if (elevOn) elevBox.checked = enr.elevation !== false;
        } catch (err) {
            inlineError(enrichStatus, err, { title: 'Saved enrichment settings could not be loaded', retry: loadEnrichment, compact: true });
        }
    }
    wfoBox.addEventListener('change', () => saveEnrichment({ wfo_source: wfoBox.checked ? wfoSource : 'off' }));
    elevBox.addEventListener('change', () => saveEnrichment({ elevation: elevBox.checked }));
    on('wfo-changed', loadEnrichment);
    on('job-finished', (job) => { if (job && job.kind === 'wfo_download') loadEnrichment(); });

    // ------------------------------------------------------------ step 3: prompt
    const promptCurrent = el('span', { class: 'prompt-current-name' }, '—');
    const promptDetails = el('button', { type: 'button', class: 'link-button', hidden: true }, 'Details');
    const promptButtons = el('div', { class: 'template-buttons-container', role: 'group', 'aria-label': 'Prompts' });
    const step3 = step(3, 'Prompt',
        el('div', { class: 'prompt-current' }, promptCurrent, promptDetails),
        promptButtons);
    step3.actions.appendChild(el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => loadPrompts() }, icon('refresh', { size: 14 }), 'Refresh'));

    function selectedPrompt() {
        return prompts.find((p) => p.name === promptName && p.valid !== false) || null;
    }

    function renderPrompts() {
        clear(promptButtons);
        if (!prompts.length) {
            promptButtons.appendChild(stateBox('empty', 'No prompts found', null, { compact: true }));
        }
        for (const p of prompts) {
            const user = p.source === 'user';
            promptButtons.appendChild(el('button', {
                type: 'button',
                class: ['template-button', user ? 'user-generated' : '', p.name === promptName ? 'selected' : ''],
                'aria-pressed': String(p.name === promptName),
                disabled: p.valid === false,
                title: p.valid === false ? (p.error || 'Invalid prompt') : `${p.name}${user ? ' (custom)' : ''}`,
                onclick: () => setPrompt(p.name),
            }, stem(p.name)));
        }
        const sel = selectedPrompt();
        promptCurrent.textContent = sel ? stem(sel.name) : 'None';
        promptDetails.hidden = !sel;
    }

    function setPrompt(name) {
        promptName = name;
        prefs.set('prompt', name);
        renderPrompts();
    }
    promptDetails.addEventListener('click', () => {
        const sel = selectedPrompt();
        if (sel) gotoTab('prompts', `${sel.source}/${sel.name}`);
    });

    async function loadPrompts() {
        replace(promptButtons, stateBox('loading', 'Loading prompts…', null, { compact: true }));
        try {
            const data = await api.get('/v1/prompts');
            prompts = (data && data.prompts) || [];
            if (!selectedPrompt()) {
                const valid = prompts.filter((p) => p.valid !== false);
                const fallback = valid.find((p) => p.name === 'SLTPvM_geolocate.yaml') || valid[0];
                promptName = fallback ? fallback.name : null;
            }
            renderPrompts();
        } catch (err) {
            prompts = [];
            promptCurrent.textContent = '—';
            promptDetails.hidden = true;
            inlineError(promptButtons, err, { title: 'Prompts could not be loaded', retry: loadPrompts, compact: true });
        }
    }

    // ------------------------------------------------------------ request building
    /** Shared form fields as [name, value] pairs, or null (after telling the user why). */
    function requestFields() {
        if (!selection.ocr.length) {
            toast('Choose at least one OCR engine in step 1.', 'warning');
            return null;
        }
        const needsParse = !ocrOnly.input.checked && !notebookMode.input.checked;
        if (needsParse && !selection.parse) {
            toast('Choose a parsing model in step 1.', 'warning');
            return null;
        }
        const prompt = selectedPrompt();
        if (needsParse && !prompt) {
            toast('Choose a prompt template in step 3.', 'warning');
            return null;
        }
        const fields = selection.ocr.map((id) => ['engines', id]);
        if (selection.parse) fields.push(['llm_model', selection.parse]);
        if (prompt) fields.push(['prompt', prompt.name]);
        if (ocrOnly.input.checked) fields.push(['ocr_only', 'true']);
        if (notebookMode.input.checked) fields.push(['notebook_mode', 'true']);
        if (skipCollage.input.checked) fields.push(['skip_label_collage', 'true']);
        fields.push(['include_wfo', String(wfoBox.checked && !wfoBox.disabled)]);
        fields.push(['include_cop90', String(elevBox.checked && !elevBox.disabled)]);
        return fields;
    }

    function formFor(fields, source) {
        const form = new FormData();
        for (const [k, v] of fields) form.append(k, v);
        if (source.file) form.append('file', source.file, source.file.name);
        else form.append('image_url', source.url);
        return form;
    }

    // ------------------------------------------------------------ saved results
    // Every press of Run saves into its own folder (or safely adds to an existing
    // folder) inside the results folder. JSON is always saved; other outputs are optional.
    let outputState = { dir: '', folders: [], output_types: { xlsx: true, label_collage: true, input_image: true, ocr_txt: true } };
    let outputMode = prefs.get('outputAppend', false) ? 'existing' : 'new';

    const outputDir = el('code', { class: 'setup-path output-dir' }, '…');
    const outputOpenHost = el('span', { class: 'output-open-host' });
    const outputBrowseBtn = canPickFolders()
        ? el('button', {
            type: 'button', class: 'button-secondary button-small',
            onclick: async () => {
                try {
                    const picked = await pickFolder();
                    if (!picked) return;
                    const saved = await api.put('/v1/settings', { output_dir: picked });
                    const { warnings: _w, ...settings } = saved || {};
                    updateCachedSettings(settings);
                    emit('output-changed');
                    toast('Results folder updated.', 'success');
                } catch (err) {
                    toastError(err, 'Could not change results folder');
                }
            },
        }, icon('folder', { size: 13 }), 'Browse')
        : null;

    const modeNewBtn = el('button', {
        type: 'button', 'aria-pressed': String(outputMode === 'new'),
        onclick: () => setOutputMode('new'),
    }, 'New folder');
    const modeExistingBtn = el('button', {
        type: 'button', 'aria-pressed': String(outputMode === 'existing'),
        onclick: () => setOutputMode('existing'),
    }, 'Add to existing');

    const outputName = el('input', {
        type: 'text', id: 'outputFolderName', class: 'output-name', maxlength: '100', spellcheck: 'false', autocomplete: 'off',
        placeholder: 'optional name', value: String(prefs.get('outputName', '') || ''),
    });
    const existingSelect = el('select', {
        id: 'outputExistingSelect', class: 'output-existing-select', 'aria-label': 'Existing folder',
        onchange: () => {
            if (existingSelect.value) {
                outputName.value = existingSelect.value;
                prefs.set('outputName', outputName.value.trim());
                showOutputChoice();
            }
        },
    });
    const outputReplace = el('input', { type: 'checkbox', id: 'outputReplace', checked: Boolean(prefs.get('outputReplace', false)) });
    const outputReplaceLabel = el('label', { class: 'check-row', for: outputReplace.id },
        outputReplace, 'Replace same-named files',
        infoTip('Off (safe): duplicates are numbered (_2, _3) so existing results are never overwritten. On: files with the same name are replaced.'));
    const outputSafeHint = el('span', { class: 'help-text output-safe-hint' }, 'Existing files are kept; duplicates are numbered automatically.');
    const outputPreview = el('code', { class: 'output-preview' });
    const outputWarning = el('div', { class: 'notice notice-warn output-warning', role: 'alert', hidden: true }, icon('alert', { size: 18 }),
        el('span', null, 'Same-named files in this folder will be replaced.'));
    const outputSaved = el('div', { class: 'output-saved', role: 'status', hidden: true });

    const outputTypeBoxes = {};
    const outputTypeRow = el('div', { class: 'output-types-row' }, OUTPUT_TYPES.map((item) => {
        const id = `vvlOutput_${item.key}`;
        const box = el('input', {
            type: 'checkbox', id, checked: true, disabled: item.required,
            onchange: () => saveOutputTypes(),
        });
        outputTypeBoxes[item.key] = box;
        return el('label', { class: ['output-type-chip', item.required ? 'is-required' : ''], for: id, title: item.tip },
            box,
            el('span', null, item.label.replace(' (.xlsx)', '')),
            item.required ? el('span', { class: 'output-req-tag' }, 'Required') : null);
    }));

    function currentOutputTypes() {
        const out = {};
        for (const item of OUTPUT_TYPES) {
            if (!item.required) out[item.key] = Boolean(outputTypeBoxes[item.key].checked);
        }
        return out;
    }

    async function saveOutputTypes() {
        const output_types = currentOutputTypes();
        outputState.output_types = output_types;
        try {
            const saved = await api.put('/v1/settings', { output_types });
            const { warnings: _w, ...settings } = saved || {};
            updateCachedSettings(settings);
            emit('output-changed', { source: 'vvl' });
        } catch (err) {
            toastError(err, 'Could not save output options');
        }
    }

    function setOutputMode(mode) {
        outputMode = mode === 'existing' ? 'existing' : 'new';
        prefs.set('outputAppend', outputMode === 'existing');
        modeNewBtn.setAttribute('aria-pressed', String(outputMode === 'new'));
        modeExistingBtn.setAttribute('aria-pressed', String(outputMode === 'existing'));
        if (outputMode === 'existing' && !outputName.value.trim() && outputState.folders.length) {
            outputName.value = outputState.folders[0].name;
            prefs.set('outputName', outputName.value.trim());
        }
        showOutputChoice();
    }

    function renderExistingDropdown() {
        const folders = outputState.folders || [];
        const currentVal = outputName.value.trim();
        replace(existingSelect,
            el('option', { value: '' }, folders.length ? 'Pick existing folder…' : 'No existing folders yet'),
            folders.map((f) => el('option', { value: f.name }, `${f.name}${f.json_count ? ` (${f.json_count})` : ''}`)));
        existingSelect.value = folders.some((f) => f.name === currentVal) ? currentVal : '';
    }

    const existingPickerWrap = el('span', { class: 'output-existing-wrap' }, existingSelect);
    const replaceWrap = el('div', { class: 'output-row output-replace-row' }, outputReplaceLabel, outputSafeHint);

    const outputDirShort = el('span', { class: 'step4-save-path mono' }, '…');
    const outputDrawerBtn = el('button', {
        type: 'button', class: 'button-secondary button-small', 'aria-expanded': 'false',
        onclick: () => toggleOutputDrawer(),
    }, 'Change ▾');
    const outputOpenBarHost = el('span', { class: 'inline-host' });

    function shortOutputPath(dir, preview) {
        const cleanDir = String(dir || '').replace(/[\\/]+$/, '');
        if (!cleanDir) return preview || 'unknown';
        const parts = cleanDir.split(/[\\/]/).filter(Boolean);
        const tail = parts.length > 2 ? `…/${parts.slice(-2).join('/')}` : cleanDir;
        return preview ? `${tail}/${preview}` : tail;
    }

    function showOutputChoice() {
        const isExisting = outputMode === 'existing';
        existingPickerWrap.hidden = !isExisting;
        replaceWrap.hidden = !isExisting;
        outputName.placeholder = isExisting ? 'folder name' : 'optional name';
        const preview = folderPreview(outputName.value, isExisting);
        outputPreview.textContent = preview;
        outputWarning.hidden = !(isExisting && outputReplace.checked);
        outputSafeHint.hidden = !(isExisting && !outputReplace.checked);
        outputDirShort.textContent = shortOutputPath(outputState.dir, preview);
        outputDirShort.title = outputState.dir ? `${outputState.dir}/${preview}` : preview;
        renderExistingDropdown();
    }

    outputName.addEventListener('input', () => {
        prefs.set('outputName', outputName.value.trim());
        showOutputChoice();
    });
    outputReplace.addEventListener('change', () => {
        prefs.set('outputReplace', outputReplace.checked);
        showOutputChoice();
    });

    async function loadOutputDir() {
        try {
            const info = await loadOutput();
            outputState = {
                dir: info.dir || '',
                folders: Array.isArray(info.folders) ? info.folders : [],
                output_types: info.output_types || { xlsx: true, label_collage: true, input_image: true, ocr_txt: true },
            };
            outputDir.textContent = outputState.dir || 'unknown';
            replace(outputOpenHost, openFolderButton(outputState.dir, 'Open'));
            replace(outputOpenBarHost, openFolderButton(outputState.dir, 'Open'));
            for (const item of OUTPUT_TYPES) {
                if (!item.required && outputTypeBoxes[item.key]) {
                    outputTypeBoxes[item.key].checked = outputState.output_types[item.key] !== false;
                }
            }
            showOutputChoice();
        } catch (_) {
            outputDir.textContent = 'unknown';
        }
    }
    on('output-changed', (detail) => {
        if (!detail || detail.source !== 'vvl') loadOutputDir();
    });

    const outputBar = el('div', { class: 'output-bar step4-dest-drawer', hidden: true },
        el('div', { class: 'output-row' },
            el('span', { class: 'output-label' }, 'Save to', infoTip('Base folder where run folders are stored.', 'start')),
            outputDir,
            outputBrowseBtn,
            outputOpenHost,
            el('button', { type: 'button', class: 'link-button', onclick: () => gotoTab('setup') }, 'Setup')),
        el('div', { class: 'output-row' },
            el('span', { class: 'output-label' }, 'Folder'),
            el('div', { class: 'org-seg', role: 'group', 'aria-label': 'Folder mode' }, modeNewBtn, modeExistingBtn),
            existingPickerWrap,
            outputName),
        replaceWrap,
        el('div', { class: 'output-row' },
            el('span', { class: 'output-label' }, 'Outputs', infoTip('JSON is always saved. Other folders are optional.', 'start')),
            outputTypeRow),
        el('div', { class: 'output-row output-row-preview' }, el('span', { class: 'output-label' }, 'This run'), outputPreview),
        outputWarning);
    function toggleOutputDrawer(force) {
        const open = typeof force === 'boolean' ? force : outputBar.hidden;
        outputBar.hidden = !open;
        outputDrawerBtn.setAttribute('aria-expanded', String(open));
        outputDrawerBtn.textContent = open ? 'Done ▴' : 'Change ▾';
    }
    showOutputChoice();
    loadOutputDir();

    /** Start this run's results folder. Null (after telling the user) when it cannot be made. */
    async function startOutput() {
        const isExisting = outputMode === 'existing';
        const name = outputName.value.trim();
        if (isExisting && !name) {
            toggleOutputDrawer(true);
            toast('Select or name a folder to add to.', 'warning');
            outputName.focus();
            return null;
        }
        try {
            return await api.post('/v1/output/batches', {
                name: name || null,
                append: isExisting,
                replace_existing: isExisting && outputReplace.checked,
                save: currentOutputTypes(),
            });
        } catch (err) {
            toastError(err, 'Could not prepare results folder');
            return null;
        }
    }

    /** Finish the run's folder (the spreadsheet is written a last time) and say where it is. */
    async function finishOutput(batch) {
        if (!batch) return;
        let summary = null;
        try {
            summary = await api.post(`/v1/output/batches/${encodeURIComponent(batch.id)}/finish`, {});
        } catch (err) {
            toastError(err, 'Could not finish results folder');
        }
        const path = (summary && summary.path) || batch.path;
        const saved = (summary && summary.saved) || {};
        const errors = (summary && summary.errors) || [];
        const count = Number(saved.json) || 0;
        replace(outputSaved,
            icon(errors.length ? 'alert' : 'check', { size: 15 }),
            el('span', null, count ? `Saved ${count} result${count === 1 ? '' : 's'} to ` : 'Nothing saved in '),
            el('code', { class: 'setup-path' }, path),
            count ? el('button', {
                type: 'button', class: 'button button-small',
                onclick: () => gotoTab('viewer', path),
            }, icon('eye', { size: 13 }), 'View results') : null,
            openFolderButton(path),
            errors.length ? el('span', { class: 'output-errors' }, `${errors.length} file${errors.length === 1 ? '' : 's'} could not be saved: ${errors[0]}`) : null);
        outputSaved.hidden = false;
        emit('output-changed');
        if (errors.length) toast('Some result files could not be saved.', 'error');
        return summary;
    }

    // ------------------------------------------------------------ step 5: results
    const historySelect = el('select', { id: 'resultHistorySelect', onchange: () => showResult(history[Number(historySelect.value)]) });
    const historyBar = el('div', { class: 'result-history-bar', hidden: true }, el('label', { for: 'resultHistorySelect' }, 'History:'), historySelect);
    const resultsArea = el('div', { class: 'results', 'aria-live': 'polite' },
        stateBox('empty', 'No results yet'));
    const coordStatus = el('div', { class: 'coord-status invalid' });
    const mapHolder = el('div', { class: 'map-holder' });
    const mapSection = el('div', { class: 'global-map-section', hidden: true }, coordStatus, mapHolder);
    const map = createMap(mapHolder);
    const step5 = step(5, 'Results', historyBar, resultsArea, mapSection);

    function fieldTable(obj) {
        const table = el('table', { class: 'field-table' });
        for (const [key, val] of Object.entries(obj)) {
            const empty = val === null || val === undefined || val === '';
            const text = empty ? '—' : (typeof val === 'object' ? JSON.stringify(val) : String(val));
            table.appendChild(el('tr', null, el('th', { scope: 'row' }, key), el('td', { class: empty ? 'field-empty' : null }, text)));
        }
        return table;
    }

    function section(title, body) {
        return el('div', { class: 'formatted-section' }, title ? el('h4', null, title) : null, body);
    }

    function formattedPanel(data) {
        const out = [];
        if (hasRecord(data)) out.push(section(null, fieldTable(data.formatted_json)));
        if (typeof data.formatted_md === 'string' && data.formatted_md.trim()) {
            out.push(section('Markdown', el('pre', { class: 'formatted-value' }, data.formatted_md)));
        }
        return out.length ? out : el('p', { class: 'help-text' }, 'None.');
    }

    function ocrPanel(data) {
        const text = typeof data.ocr === 'string' ? data.ocr : (data.ocr ? JSON.stringify(data.ocr, null, 2) : '');
        return text.trim() ? el('pre', { class: 'formatted-value' }, text) : el('p', { class: 'help-text' }, 'None.');
    }

    function enrichmentPanel(data) {
        const out = [];
        if (data.WFO_info && typeof data.WFO_info === 'object' && Object.keys(data.WFO_info).length) {
            out.push(section('World Flora Online', fieldTable(data.WFO_info)));
        }
        if (data.COP90_elevation_m !== undefined && data.COP90_elevation_m !== null && data.COP90_elevation_m !== '') {
            out.push(section('Elevation', el('p', null, el('strong', null, `${data.COP90_elevation_m} m`))));
        }
        return out.length ? out : el('p', { class: 'help-text' }, 'None.');
    }

    function usagePanel(data) {
        const rows = [];
        const num = (v) => (Number.isFinite(Number(v)) ? Number(v).toLocaleString('en-US') : '—');
        const cost = (v) => (Number(v) > 0 ? `$${Number(v).toFixed(6)}` : '—');
        if (data.ocr_info && typeof data.ocr_info === 'object') {
            for (const [model, info] of Object.entries(data.ocr_info)) {
                if (info && typeof info === 'object') rows.push(['OCR', model, info.tokens_in, info.tokens_out, info.thinking_tokens, info.total_cost]);
            }
        }
        const p = data.parsing_info;
        if (p && typeof p === 'object' && p.model) rows.push(['Parsing', p.model, p.input, p.output, p.thinking_tokens, p.total_cost]);
        if (!rows.length) return el('p', { class: 'help-text' }, 'None.');
        return el('div', { class: 'table-wrap' }, el('table', { class: 'data' },
            el('thead', null, el('tr', null, ['Stage', 'Model', 'In', 'Out', 'Thinking', 'Cost'].map((t) => el('th', { scope: 'col' }, t)))),
            el('tbody', null, rows.map((r) => el('tr', null, el('td', null, r[0]), el('td', null, r[1]), el('td', null, num(r[2])), el('td', null, num(r[3])), el('td', null, num(r[4])), el('td', null, cost(r[5])))))));
    }

    function collageOf(data) {
        const b64 = data.collage_info && data.collage_info.base64image_text_collage;
        if (typeof b64 !== 'string' || !b64 || !BASE64_RE.test(b64)) return null;
        const format = /^(jpeg|png|webp)$/.test(String(data.collage_image_format || '')) ? data.collage_image_format : 'jpeg';
        return { b64, type: `image/${format}`, ext: format === 'jpeg' ? 'jpg' : format };
    }

    function displayJson(data) {
        return JSON.stringify(data, (key, value) => ((key === 'base64image_text_collage' || key === 'base64image_input_resized')
            && typeof value === 'string' && value.length > 200
            ? `<image data, ${value.length.toLocaleString('en-US')} characters, included in JSON download>` : value), 2);
    }

    function zoomImage(src, title) {
        openModal({ title, className: 'modal-image', body: el('img', { src, alt: title }) });
    }

    function showResult(item) {
        if (!item) return;
        const { data, base } = item;
        const md = typeof data.formatted_md === 'string' ? data.formatted_md.trim() : '';
        const controls = el('div', { class: 'json-controls' },
            el('button', { type: 'button', class: 'button-secondary', onclick: async () => toast((await copyText(JSON.stringify(data, null, 2))) ? 'Copied.' : 'Copy failed.', 'info') }, 'Copy'),
            el('button', { type: 'button', class: 'button-secondary', onclick: () => downloadText(JSON.stringify(data, null, 2), `${base}.json`, 'application/json') }, icon('download', { size: 14 }), 'JSON'),
            md ? el('button', { type: 'button', class: 'button-secondary', onclick: () => downloadText(md, `${base}.md`, 'text/markdown;charset=utf-8') }, icon('download', { size: 14 }), 'Markdown') : null);
        const tabs = tabStrip({
            label: 'Result views', className: 'result-tab', listClass: 'result-tabs', panelClass: 'result-tab-content',
            tabs: [
                { id: 'formatted', label: 'Fields', panel: el('div', null, formattedPanel(data)) },
                { id: 'ocr', label: 'OCR', panel: el('div', null, ocrPanel(data)) },
                { id: 'enrichment', label: 'Enrichment', panel: el('div', null, enrichmentPanel(data)) },
                { id: 'usage', label: 'Usage', panel: el('div', null, usagePanel(data)) },
                { id: 'raw', label: 'Raw', panel: el('pre', { class: 'json-content' }, displayJson(data)) },
            ],
        });
        const collage = collageOf(data);
        const imageBox = el('div', { class: 'image-result-container' }, el('h4', null, 'Label crop'));
        if (collage) {
            const src = `data:${collage.type};base64,${collage.b64.replace(/\s+/g, '')}`;
            imageBox.append(
                el('button', { type: 'button', class: 'image-button', 'aria-label': 'Enlarge image', onclick: () => zoomImage(src, 'Label crop') },
                    el('img', { class: 'processed-image', src, alt: 'Label crop' })),
                el('div', { class: 'image-actions' }, el('button', {
                    type: 'button', class: 'button-secondary',
                    onclick: () => downloadBlob(base64ToBlob(collage.b64.replace(/\s+/g, ''), collage.type), `${base}_collage.${collage.ext}`),
                }, icon('download', { size: 14 }), 'Download')));
        } else {
            imageBox.appendChild(el('p', { class: 'no-image-msg' }, 'None'));
        }
        replace(resultsArea,
            data.engine_notice ? el('div', { class: 'notice notice-demo', role: 'alert' }, icon('alert', { size: 20 }), el('span', null, String(data.engine_notice))) : null,
            el('div', { class: 'split-results-container' },
                el('div', { class: 'json-result-container' }, controls, tabs.list, tabs.panels),
                imageBox));

        const coords = coordsOf(data);
        mapSection.hidden = false;
        coordStatus.className = `coord-status ${coords ? 'valid' : 'invalid'}`;
        if (coords) {
            const text = `${coords.lat.toFixed(4)}, ${coords.lon.toFixed(4)}`;
            replace(coordStatus, icon('pin', { size: 16 }), el('span', { class: 'coord-text' }, text),
                el('button', { type: 'button', class: 'link-button', onclick: async () => toast((await copyText(text)) ? 'Copied.' : 'Copy failed.', 'info') }, 'Copy'),
                externalLink('OpenStreetMap', `https://www.openstreetmap.org/?mlat=${coords.lat}&mlon=${coords.lon}#map=10/${coords.lat}/${coords.lon}`));
            map.setPoint(coords.lat, coords.lon, data.formatted_json.scientificName || text);
        } else {
            replace(coordStatus, 'No coordinates');
            map.clearPoint();
        }
    }

    function renderHistory(index) {
        replace(historySelect, history.map((h, i) => el('option', { value: String(i) }, `${h.time} — ${h.label}`)));
        historySelect.value = String(index);
        historyBar.hidden = history.length < 2;
    }

    /**
     * Add a response (single image or a PDF with pages) to the history and show it.
     * Downloads are named after the file name in the response; `fileName` is used
     * only when the response has none.
     */
    function addResult(label, data, fileName = label) {
        const time = new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const entries = Array.isArray(data.pages)
            ? data.pages.map((page, i) => ({
                time, label: `${data.source_pdf || label} — page ${i + 1}`,
                base: stem(page.filename || `${stem(data.source_pdf || fileName)}__page_${i + 1}`),
                data: { ...page, engine_notice: page.engine_notice || data.engine_notice },
            }))
            : [{ time, label, base: stem(data.filename || fileName), data }];
        if (!entries.length) {
            replace(resultsArea, stateBox('empty', 'The document had no pages to process'));
            return;
        }
        history.unshift(...entries);
        history.length = Math.min(history.length, HISTORY_LIMIT);
        renderHistory(0);
        showResult(history[0]);
    }

    /** One line saying what a local-model run is waiting for, from the engine's state. */
    function stageText(engine, used, seen) {
        const m = (engine && engine.managed) || {};
        const name = localLabels.get(m.loaded_model) || 'the model';
        switch (m.state) {
            case 'starting':
                return 'Starting the engine…';
            case 'loading_model':
                return `Loading ${name} into memory. Large models take a minute or more…`;
            case 'stopping':
                return used.all.length > 1 ? 'Switching to the next model…' : 'Restarting the engine…';
            case 'ready':
                if (!m.active_requests) return seen.worked ? 'Finishing up…' : 'Preparing the image…';
                seen.worked = true;
                if (!used.parse) return 'Reading the label…';
                // One image, one model for both steps: the engine's log shows which step it is on.
                if (seen.steps === 1) return 'Reading the label…';
                if (seen.steps >= 2) return 'Parsing the text into fields…';
                if (used.parse && used.ocr.length && !used.ocr.includes(used.parse)) {
                    return m.loaded_model === used.parse ? 'Parsing the text into fields…' : 'Reading the label…';
                }
                if (!used.ocr.length) return 'Parsing the text into fields…';
                return 'Reading the label, then parsing the text into fields…';
            case 'not_installed':
                return 'The engine is not installed.';
            default:
                return 'Preparing the image…';
        }
    }

    /**
     * Watch a run in progress: a clock, and for local models the engine's state.
     * onStage(text) is called only when the line changes. Returns stop().
     */
    function watchRun({ onTick, onStage, single = false }) {
        const started = Date.now();
        const used = localModelsInUse();
        // Steps can be told apart only for one image going through one local model.
        const countSteps = single && selection.ocr.length === 1 && used.ocr.length === 1 && (!used.parse || used.parse === used.ocr[0]);
        const seen = { worked: false, steps: 0 };
        let logCursor = null;
        let stopped = false;
        let last = null;
        const say = (text) => {
            if (text !== last) {
                last = text;
                onStage(text);
            }
        };
        say(used.all.length ? 'Preparing the image…' : 'Working…');
        onTick(0);
        const clock = setInterval(() => onTick((Date.now() - started) / 1000), 1000);
        let timer = null;
        const readSteps = async () => {
            // Each request the engine begins is one line in its log: the first is OCR, the second parsing.
            const query = logCursor === null ? { limit: '1' } : { after: String(logCursor), limit: '500' };
            const res = await api.get('/v1/engine/logs', { query, timeoutMs: 10000 });
            if (logCursor !== null && res && Array.isArray(res.lines)) {
                seen.steps += res.lines.filter((l) => l && typeof l.text === 'string' && /launch_slot_.*processing task/.test(l.text)).length;
            }
            if (res && Number.isFinite(res.next)) logCursor = res.next;
        };
        const poll = async () => {
            timer = null;
            try {
                if (countSteps) await readSteps().catch(() => {});
                const engine = await api.get('/v1/engine', { timeoutMs: 10000 });
                if (!stopped) say(stageText(engine, used, seen));
            } catch (_) { /* the run itself reports a server that stopped */ }
            if (!stopped) timer = setTimeout(poll, ENGINE_POLL_MS);
        };
        if (used.all.length) {
            if (countSteps) readSteps().catch(() => {}); // remember where the log is now
            timer = setTimeout(poll, 400);
        }
        return () => {
            stopped = true;
            clearInterval(clock);
            if (timer) clearTimeout(timer);
        };
    }

    /**
     * source: {file} or {url}. For a URL, `label` is its name from the URL name
     * parser (or the URL itself when that is not known yet); the result is then
     * listed under the file name the server reports for the image it fetched.
     */
    async function runSingle(source, label, timeoutMs) {
        if (busy) return;
        const fields = requestFields();
        if (!fields) return;
        setBusy(true);
        const batch = await startOutput();
        if (!batch) {
            setBusy(false);
            return;
        }
        fields.push(['output_batch', batch.id]);
        const controller = new AbortController();
        const stage = el('div', { class: 'vv-loader-stage', role: 'status' });
        const clock = el('span', { class: 'vv-loader-time', 'aria-hidden': 'true' });
        const stopBtn = el('button', {
            type: 'button', class: 'button-secondary button-danger button-small',
            onclick: () => controller.abort(),
        }, 'Stop');
        replace(resultsArea, el('div', { class: 'vv-loader' }, el('span', { class: 'spinner', 'aria-hidden': 'true' }),
            el('div', { class: 'vv-loader-text' }, el('div', { class: 'vv-loader-title' }, `Processing ${label}`), stage),
            clock, stopBtn));
        const stopWatching = watchRun({
            single: !/\.pdf$/i.test(label),
            onTick: (seconds) => {
                clock.textContent = fmtClock(seconds);
            },
            onStage: (text) => {
                stage.textContent = text;
            },
        });
        mapSection.hidden = true;
        step5.node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        try {
            const data = await api.postForm(source.file ? '/process' : '/process-url', formFor(fields, source),
                { timeoutMs, signal: controller.signal });
            if (!data || typeof data !== 'object') throw new Error('The server sent an empty response.');
            const fetchedName = source.url && typeof data.filename === 'string' && data.filename ? data.filename : null;
            addResult(fetchedName || label, data, source.url ? (source.fileName || 'image') : label);
        } catch (err) {
            if (controller.signal.aborted) replace(resultsArea, stateBox('empty', 'Stopped'));
            else inlineError(resultsArea, err, { title: `Could not process ${label}` });
        } finally {
            stopWatching();
            await finishOutput(batch);
            setBusy(false);
        }
    }

    // ------------------------------------------------------------ step 4: inputs (3-pane studio)
    const previewStatusBadge = el('span', { class: 'step4-preview-badge', hidden: true });
    const previewCanvas = el('div', { class: 'step4-preview-canvas' }, el('p', { class: 'no-image-msg' }, 'No image selected'));
    const previewFname = el('div', { class: 'step4-preview-fname' });
    const previewMeta = el('div', { class: 'step4-preview-meta' });
    const previewZoomBtn = el('button', { type: 'button', class: 'button-secondary button-small', hidden: true }, 'Zoom');
    const previewFoot = el('div', { class: 'step4-preview-foot', hidden: true },
        el('div', { class: 'step4-preview-info' }, previewFname, previewMeta),
        previewZoomBtn);
    const previewPane = el('div', { class: 'step4-preview' },
        el('div', { class: 'step4-preview-head' }, el('h4', null, 'Preview'), previewStatusBadge),
        previewCanvas,
        previewFoot);

    let previewObjectUrl = null;
    let previewAbort = null;
    let previewToken = 0;
    let previewZoomTarget = null;
    const pdfPreviewCache = new Map(); // `${fileKey}:${page}` -> response

    previewZoomBtn.addEventListener('click', () => {
        if (previewZoomTarget) zoomImage(previewZoomTarget.src, previewZoomTarget.title);
    });

    function resetPreviewResources() {
        previewToken += 1;
        if (previewAbort) {
            previewAbort.abort();
            previewAbort = null;
        }
        if (previewObjectUrl) {
            URL.revokeObjectURL(previewObjectUrl);
            previewObjectUrl = null;
        }
        previewZoomTarget = null;
        return previewToken;
    }

    function setPreviewBadge(text, kind = '') {
        if (!text) {
            previewStatusBadge.hidden = true;
            previewStatusBadge.textContent = '';
            previewStatusBadge.className = 'step4-preview-badge';
            return;
        }
        previewStatusBadge.hidden = false;
        previewStatusBadge.textContent = text;
        previewStatusBadge.className = `step4-preview-badge${kind ? ` is-${kind}` : ''}`;
    }

    function previewStepper(index, total, onStep) {
        if (!(total > 1)) return null;
        const prev = el('button', { type: 'button', 'aria-label': 'Previous preview', onclick: () => onStep(-1) }, '‹');
        const next = el('button', { type: 'button', 'aria-label': 'Next preview', onclick: () => onStep(1) }, '›');
        return el('div', { class: 'step4-preview-nav' }, prev, el('span', null, `${index + 1} / ${total}`), next);
    }

    function showPreviewEmpty(message = 'No image selected') {
        resetPreviewResources();
        setPreviewBadge('');
        replace(previewCanvas, el('p', { class: 'no-image-msg' }, message));
        previewFoot.hidden = true;
        previewZoomBtn.hidden = true;
    }

    function showPreviewLoading(name, meta, nav = null) {
        setPreviewBadge('Loading…', 'info');
        replace(previewCanvas,
            el('div', { class: 'step4-preview-loading' },
                el('span', { class: 'spinner', 'aria-hidden': 'true' }),
                el('span', null, 'Loading preview…')),
            nav);
        previewFname.textContent = name || '';
        previewFname.title = name || '';
        previewMeta.textContent = meta || '';
        previewFoot.hidden = !name;
        previewZoomBtn.hidden = true;
    }

    function showPreviewImage({ src, name, meta, badge, badgeKind = 'ok', nav = null }) {
        previewZoomTarget = { src, title: name || 'Specimen preview' };
        setPreviewBadge(badge, badgeKind);
        const img = el('img', {
            src,
            alt: `Preview of ${name || 'specimen'}`,
            title: 'Click to enlarge',
            onclick: () => zoomImage(src, name || 'Specimen preview'),
        });
        replace(previewCanvas, img, nav);
        previewFname.textContent = name || '';
        previewFname.title = name || '';
        previewMeta.textContent = meta || '';
        previewFoot.hidden = !(name || meta);
        previewZoomBtn.hidden = false;
        return img;
    }

    function showPreviewError({ name, reason, onRetry = null, nav = null }) {
        setPreviewBadge('Unavailable', 'warn');
        replace(previewCanvas,
            el('div', { class: 'step4-preview-error' },
                icon('alert', { size: 20 }),
                el('strong', null, 'Could not load preview'),
                el('p', null, reason || 'This image could not be loaded for preview.'),
                onRetry ? el('button', { type: 'button', class: 'button-secondary button-small', onclick: onRetry }, 'Retry') : null),
            nav);
        previewFname.textContent = name || '';
        previewFname.title = name || '';
        previewMeta.textContent = '';
        previewFoot.hidden = !name;
        previewZoomBtn.hidden = true;
    }

    async function previewFileViaBackend(file, { page = null, nav = null, token, onPdfMeta = null }) {
        const controller = new AbortController();
        previewAbort = controller;
        const fd = new FormData();
        fd.append('file', file, file.name);
        if (page !== null) fd.append('page', String(page));
        try {
            const res = await api.postForm('/v1/preview-file', fd, { timeoutMs: 30000, signal: controller.signal, background: true });
            if (token !== previewToken) return;
            if (!res || !res.data_url) throw new Error('The server returned an empty preview.');
            if (page !== null && typeof onPdfMeta === 'function') onPdfMeta(res);
            const dims = res.width && res.height ? `${res.width} × ${res.height}` : '';
            const size = file.size ? fmtBytes(file.size) : '';
            const meta = [res.format, dims, size].filter(Boolean).join(' · ');
            const badge = res.page_count ? `Page ${(res.page || 0) + 1} of ${res.page_count}` : 'Local file';
            const updatedNav = res.page_count > 1
                ? previewStepper(res.page || 0, res.page_count, (delta) => stepPdfPage(delta))
                : nav;
            showPreviewImage({ src: res.data_url, name: file.name, meta, badge, badgeKind: res.page_count ? 'info' : 'ok', nav: updatedNav });
        } catch (err) {
            if (token !== previewToken || controller.signal.aborted) return;
            showPreviewError({ name: file.name, reason: plainError(err), nav });
        }
    }

    function showLocalFilePreview(file, { nav = null } = {}) {
        const token = resetPreviewResources();
        if (!file) {
            showPreviewEmpty();
            return;
        }
        const extNeedsBackend = /\.(tiff?|heic|heif)$/i.test(file.name);
        const isBrowserImage = (file.type || '').startsWith('image/') && !extNeedsBackend;
        const size = file.size ? fmtBytes(file.size) : '';
        if (!isBrowserImage) {
            showPreviewLoading(file.name, size, nav);
            previewFileViaBackend(file, { nav, token });
            return;
        }
        previewObjectUrl = URL.createObjectURL(file);
        const url = previewObjectUrl;
        const img = showPreviewImage({ src: url, name: file.name, meta: size, badge: 'Local file', badgeKind: 'ok', nav });
        img.addEventListener('load', () => {
            if (token !== previewToken) return;
            const dims = img.naturalWidth && img.naturalHeight ? `${img.naturalWidth} × ${img.naturalHeight}` : '';
            previewMeta.textContent = [dims, size].filter(Boolean).join(' · ');
        });
        img.addEventListener('error', () => {
            if (token !== previewToken) return;
            showPreviewLoading(file.name, size, nav);
            previewFileViaBackend(file, { nav, token });
        });
    }

    async function showRemoteUrlPreview(url, { label = '', nav = null, refresh = false } = {}) {
        const token = resetPreviewResources();
        const clean = String(url || '').trim();
        if (!isHttpUrl(clean)) {
            showPreviewEmpty('Enter a valid http(s) image URL');
            return;
        }
        const displayName = label || clean;
        showPreviewLoading(displayName, 'Fetching via backend proxy…', nav);
        const controller = new AbortController();
        previewAbort = controller;
        try {
            const res = await api.post('/v1/preview-url', { url: clean, refresh },
                { timeoutMs: 30000, signal: controller.signal, background: true });
            if (token !== previewToken) return;
            if (!res || !res.data_url) throw new Error('The server returned an empty preview.');
            const dims = res.width && res.height ? `${res.width} × ${res.height}` : '';
            const meta = [res.format, dims, res.cached ? 'Cached' : 'Via proxy'].filter(Boolean).join(' · ');
            showPreviewImage({
                src: res.data_url,
                name: label || res.filename || clean,
                meta,
                badge: 'Via proxy',
                badgeKind: 'info',
                nav,
            });
        } catch (err) {
            if (token !== previewToken || controller.signal.aborted) return;
            showPreviewError({
                name: displayName,
                reason: plainError(err),
                nav,
                onRetry: () => showRemoteUrlPreview(clean, { label, nav, refresh: true }),
            });
        }
    }

    // ---- Image URL
    const urlInput = el('input', { type: 'url', id: 'imageUrl', placeholder: 'https://…', 'aria-label': 'Image URL', autocomplete: 'off', spellcheck: 'false' });
    let namingUrl = false;
    let urlPreviewTimer = null;

    async function triggerUrlRun() {
        const url = urlInput.value.trim();
        if (!isHttpUrl(url)) {
            toast('Enter a valid image URL.', 'warning');
            urlInput.focus();
            return;
        }
        if (busy || namingUrl) return;
        namingUrl = true;
        let fileName = null;
        try {
            fileName = (await namesForUrls([url])).get(url) || null;
        } catch (_) {
            fileName = null; // the run still works; the result carries the file name
        } finally {
            namingUrl = false;
        }
        runSingle({ url, fileName }, fileName || url, NO_TIMEOUT);
    }

    function scheduleUrlPreview(immediate = false) {
        if (urlPreviewTimer) clearTimeout(urlPreviewTimer);
        urlPreviewTimer = null;
        const url = urlInput.value.trim();
        if (!url) {
            if (activeInputTab === 'url') showPreviewEmpty('Paste an image URL to preview');
            return;
        }
        if (!isHttpUrl(url)) return;
        const run = () => {
            if (activeInputTab === 'url') showRemoteUrlPreview(url);
        };
        if (immediate) run();
        else urlPreviewTimer = setTimeout(run, 550);
    }

    urlInput.addEventListener('input', () => scheduleUrlPreview(false));
    urlInput.addEventListener('paste', () => setTimeout(() => scheduleUrlPreview(true), 20));
    urlInput.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter') triggerUrlRun();
    });
    const urlPanel = el('div', { class: 'step4-pane-body' },
        el('div', { class: 'form-group' },
            el('label', { for: 'imageUrl' }, 'Image URL'),
            el('div', { class: 'step4-url-row' },
                urlInput,
                el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => scheduleUrlPreview(true) }, 'Preview')),
            el('div', { class: 'example-urls' }, el('span', null, 'Try:'),
                EXAMPLE_URLS.map(([name, url]) => el('button', {
                    type: 'button', class: 'link-button',
                    onclick: () => {
                        urlInput.value = url;
                        scheduleUrlPreview(true);
                    },
                }, name)))));

    // ---- Local image upload
    let singleImageFile = null;
    const fileInput = el('input', { type: 'file', id: 'fileInput', accept: 'image/*,.heic,.heif,.tif,.tiff' });
    const fileSummary = el('p', { class: 'help-text step4-picked-info' }, 'JPG, PNG, TIFF, HEIC, WebP, or BMP.');
    function setSingleImage(file) {
        singleImageFile = file || null;
        fileSummary.textContent = singleImageFile
            ? `${singleImageFile.name}${singleImageFile.size ? ` (${fmtBytes(singleImageFile.size)})` : ''}`
            : 'JPG, PNG, TIFF, HEIC, WebP, or BMP.';
        updateRunActionBar();
        if (activeInputTab === 'file') {
            if (singleImageFile) showLocalFilePreview(singleImageFile);
            else showPreviewEmpty('Choose or drop an image');
        }
    }
    fileInput.addEventListener('change', () => setSingleImage(fileInput.files[0] || null));
    const singleDropZone = el('div', { class: 'folder-drop-zone step4-drop-compact' },
        el('p', null, 'Drop an image here or choose a file'),
        fileInput,
        fileSummary);
    for (const name of ['dragenter', 'dragover']) {
        singleDropZone.addEventListener(name, (ev) => { ev.preventDefault(); singleDropZone.classList.add('drag-over'); });
    }
    singleDropZone.addEventListener('dragleave', () => singleDropZone.classList.remove('drag-over'));
    singleDropZone.addEventListener('drop', (ev) => {
        ev.preventDefault();
        singleDropZone.classList.remove('drag-over');
        const dropped = [...(ev.dataTransfer.files || [])].find((f) => (f.type || '').startsWith('image/') || IMAGE_NAME_RE.test(f.name));
        if (dropped) setSingleImage(dropped);
    });
    const filePanel = el('div', { class: 'step4-pane-body' }, singleDropZone);

    // ---- PDF upload
    let pdfFile = null;
    let pdfPageIndex = 0;
    let pdfPageCount = 0;
    const pdfInput = el('input', { type: 'file', id: 'pdfInput', accept: '.pdf,application/pdf' });
    const pdfSummary = el('p', { class: 'help-text step4-picked-info' }, 'Each page runs as a separate image.');
    const pdfRailBadge = el('span', { class: 'step4-rail-badge', hidden: true });

    function previewPdfPage(pageIdx) {
        if (!pdfFile) {
            showPreviewEmpty('Choose a PDF document');
            return;
        }
        const safeIdx = pdfPageCount > 0 ? Math.max(0, Math.min(pdfPageCount - 1, pageIdx)) : Math.max(0, pageIdx);
        pdfPageIndex = safeIdx;
        const key = `${pdfFile.name}:${pdfFile.size}:${pdfFile.lastModified}:${safeIdx}`;
        const cached = pdfPreviewCache.get(key);
        if (cached) {
            resetPreviewResources();
            const nav = cached.page_count > 1 ? previewStepper(safeIdx, cached.page_count, (d) => stepPdfPage(d)) : null;
            const dims = cached.width && cached.height ? `${cached.width} × ${cached.height}` : '';
            showPreviewImage({
                src: cached.data_url,
                name: pdfFile.name,
                meta: ['PDF', dims, fmtBytes(pdfFile.size)].filter(Boolean).join(' · '),
                badge: `Page ${safeIdx + 1} of ${cached.page_count}`,
                badgeKind: 'info',
                nav,
            });
            return;
        }
        const token = resetPreviewResources();
        const nav = pdfPageCount > 1 ? previewStepper(safeIdx, pdfPageCount, (d) => stepPdfPage(d)) : null;
        showPreviewLoading(pdfFile.name, `Rendering page ${safeIdx + 1}…`, nav);
        previewFileViaBackend(pdfFile, {
            page: safeIdx,
            nav,
            token,
            onPdfMeta: (res) => {
                pdfPreviewCache.set(key, res);
                if (pdfPreviewCache.size > 24) pdfPreviewCache.delete(pdfPreviewCache.keys().next().value);
                pdfPageCount = Number(res.page_count) || 0;
                if (pdfPageCount > 0) {
                    pdfSummary.textContent = `${pdfFile.name} · ${pdfPageCount} page${pdfPageCount === 1 ? '' : 's'} (${fmtBytes(pdfFile.size)})`;
                    pdfRailBadge.textContent = `${pdfPageCount}p`;
                    pdfRailBadge.hidden = false;
                }
                updateRunActionBar();
            },
        });
    }

    function stepPdfPage(delta) {
        if (!pdfFile || pdfPageCount <= 1) return;
        previewPdfPage((pdfPageIndex + delta + pdfPageCount) % pdfPageCount);
    }

    function setPdfFile(file) {
        pdfFile = file || null;
        pdfPageIndex = 0;
        pdfPageCount = 0;
        pdfRailBadge.hidden = true;
        pdfSummary.textContent = pdfFile
            ? `${pdfFile.name}${pdfFile.size ? ` (${fmtBytes(pdfFile.size)})` : ''}`
            : 'Each page runs as a separate image.';
        updateRunActionBar();
        if (activeInputTab === 'pdf') {
            if (pdfFile) previewPdfPage(0);
            else showPreviewEmpty('Choose a PDF document');
        }
    }
    pdfInput.addEventListener('change', () => setPdfFile(pdfInput.files[0] || null));
    const pdfDropZone = el('div', { class: 'folder-drop-zone step4-drop-compact' },
        el('p', null, el('label', { for: 'pdfInput' }, 'PDF document', infoTip('Each page runs as a separate image.'))),
        pdfInput,
        pdfSummary);
    for (const name of ['dragenter', 'dragover']) {
        pdfDropZone.addEventListener(name, (ev) => { ev.preventDefault(); pdfDropZone.classList.add('drag-over'); });
    }
    pdfDropZone.addEventListener('dragleave', () => pdfDropZone.classList.remove('drag-over'));
    pdfDropZone.addEventListener('drop', (ev) => {
        ev.preventDefault();
        pdfDropZone.classList.remove('drag-over');
        const dropped = [...(ev.dataTransfer.files || [])].find((f) => f.type === 'application/pdf' || /\.pdf$/i.test(f.name));
        if (dropped) setPdfFile(dropped);
    });
    const pdfPanel = el('div', { class: 'step4-pane-body' }, pdfDropZone);

    // ---- batches (URL list and folder share one runner)
    function batchUi(idPrefix) {
        const slider = el('input', { type: 'range', id: `${idPrefix}Concurrency`, min: '1', max: String(BATCH_PARALLEL_MAX), value: String(Math.min(BATCH_PARALLEL_MAX, prefs.get('concurrency', 4))) });
        const value = el('span', { class: 'concurrency-value' }, slider.value);
        const note = el('p', { class: 'help-text concurrency-note', id: `${idPrefix}ConcurrencyNote`, hidden: true });
        slider.setAttribute('aria-describedby', note.id);
        const item = { slider, value, note, touched: false, touchedByCap: false, modeKey: undefined };
        sliders.push(item);
        slider.addEventListener('input', () => {
            value.textContent = slider.value;
            item.touched = true;
            item.touchedByCap = true;
            // Remembered for other models; a choice made for the local engine's limit is not.
            if (!localModelsInUse().all.length && !openRouterLimit()) prefs.set('concurrency', Number(slider.value));
            applyConcurrencyLimit();
        });
        const bar = el('div', { class: 'progress-bar' });
        const text = el('span', { class: 'progress-text' });
        const stage = el('span', { class: 'progress-stage' });
        const count = el('span', { class: 'progress-count' });
        const downloads = el('div', { class: 'progress-download-options' });
        const stop = el('button', { type: 'button', class: 'button-secondary button-danger button-small', hidden: true }, 'Stop');
        const progress = el('div', { class: 'batch-progress', hidden: true },
            el('div', { class: 'progress-track', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100' }, bar),
            el('div', { class: 'progress-stats' }, el('span', { class: 'progress-status', role: 'status' }, text, stage), el('span', { class: 'row' }, count, stop)),
            downloads);
        const results = el('div', { class: 'batch-results' });
        const parallelWrap = el('div', { class: 'step4-parallel-group' },
            el('div', { class: 'concurrency-selector' }, el('label', { for: slider.id }, 'Parallel:'), slider, value),
            note);
        const outputWrap = el('div', { class: 'step4-batch-panel' }, progress, results);
        return {
            slider, bar, text, stage, count, downloads, stop, progress, results, parallelWrap, outputWrap,
        };
    }

    /** Show quick links to the saved run folder and Viewer once a batch finishes. */
    function batchFinishedLinks(ui, summary, batch) {
        const path = (summary && summary.path) || (batch && batch.path);
        const count = Number(summary && summary.saved && summary.saved.json) || 0;
        if (!path || !count) {
            clear(ui.downloads);
            return;
        }
        replace(ui.downloads,
            el('button', {
                type: 'button', class: 'button button-small',
                onclick: () => gotoTab('viewer', path),
            }, icon('eye', { size: 13 }), 'View results'),
            openFolderButton(path));
    }

    /**
     * items: [{name, fileName, source, url? | file?}]. `name` is what the progress
     * rows show; `fileName` names the saved file. For a URL both are replaced by
     * the file name in the response once the image has been fetched.
     *
     * Local batches frontload the label detector across all images as fast as
     * possible, then unload the detector so the local LLM can use all available
     * GPU/unified/CPU memory. OpenRouter batches run collages and LLM calls
     * simultaneously.
     */
    async function runBatch(items, ui) {
        if (busy) return;
        const fields = requestFields();
        if (!fields) return;
        setBusy(true);
        const batch = await startOutput();
        if (!batch) {
            setBusy(false);
            return;
        }
        fields.push(['output_batch', batch.id]);
        const concurrency = Number(ui.slider.value) || 1;
        // The server lets this many images be with the models at once; the rest wait with their collage built.
        fields.push(['parallel', String(concurrency)]);
        const usesLocal = localModelsInUse().all.length > 0;
        const needsCollage = !notebookMode.input.checked && !skipCollage.input.checked;
        const frontload = usesLocal && needsCollage;
        // Two LLM passes when the engine says so (models that cannot be loaded together,
        // or the Engine setting with multiple local models), and only when parsing is active.
        const plan = usesLocal && needsParse() ? await loadEngineInfo() : null;
        const staged = Boolean(plan && plan.staged);
        let phase = frontload ? 'Preparing labels' : (staged ? 'Reading labels' : 'Processing');
        let collaged = 0;
        let read = 0;
        const results = new Array(items.length);
        const controller = new AbortController();
        const pendingStageTokens = new Set();
        let done = 0;
        let notice = null;
        clear(ui.results);
        clear(ui.downloads);
        ui.progress.hidden = false;
        ui.stop.hidden = false;
        ui.stop.onclick = () => controller.abort();
        const update = () => {
            const totalSteps = (frontload ? 1 : 0) + (staged ? 2 : 1);
            const prefix = (n) => (totalSteps > 1 ? `Step ${n} of ${totalSteps}: ` : '');
            let stepDone = done;
            let running = `${prefix(totalSteps)}Processing ${done} of ${items.length}…`;
            if (phase === 'Preparing labels') {
                stepDone = Math.min(items.length, collaged + done);
                running = `${prefix(1)}Detecting labels ${stepDone} of ${items.length}…`;
            } else if (phase === 'Unloading detector') {
                stepDone = items.length;
                running = `${prefix(1)}Labels ready — freeing memory…`;
            } else if (staged && phase === 'Reading labels') {
                const stepNum = frontload ? 2 : 1;
                stepDone = Math.min(items.length, read + done);
                running = `${prefix(stepNum)}Reading labels ${stepDone} of ${items.length}…`;
            } else if (staged && phase === 'Parsing') {
                stepDone = done;
                running = `${prefix(totalSteps)}Parsing ${done} of ${items.length}…`;
            }
            const finishedAll = done === items.length;
            const shownDone = controller.signal.aborted ? done : (finishedAll ? done : stepDone);
            const pct = items.length ? Math.min(100, Math.round((shownDone / items.length) * 100)) : 100;
            ui.bar.style.width = `${pct}%`;
            ui.bar.parentElement.setAttribute('aria-valuenow', String(pct));
            ui.count.textContent = `${shownDone}/${items.length}`;
            ui.text.textContent = controller.signal.aborted ? 'Stopped' : (finishedAll ? 'Processing complete' : running);
        };
        update();
        let clockText = '';
        let stageLine = '';
        const showStage = () => {
            ui.stage.textContent = [stageLine, clockText].filter(Boolean).join(' · ');
        };
        const stopWatching = watchRun({
            onTick: (seconds) => {
                clockText = fmtClock(seconds);
                showStage();
            },
            onStage: (line) => {
                // Only the engine's own states are worth showing beside a batch counter.
                stageLine = /engine|Loading|Switching/.test(line) ? line : '';
                showStage();
            },
        });

        const openBatchItem = async (result) => {
            const stemName = result.response && result.response.output_stem;
            if (stemName && batch && batch.id) {
                try {
                    const full = await api.get(`/v1/output/batches/${encodeURIComponent(batch.id)}/item/${encodeURIComponent(stemName)}`);
                    if (full && typeof full === 'object') {
                        addResult(result.name, full, result.fileName);
                        step5.node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                        return;
                    }
                } catch (_) { /* fall back to the compact record */ }
            }
            addResult(result.name, result.response, result.fileName);
            step5.node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        };

        const record = (i, result) => {
            results[i] = result;
            done += 1;
            update();
            const parseFailed = result.success && needsParse() && result.response
                && result.response.success && result.response.success.llm === 'False';
            const detail = !result.success
                ? result.error
                : (parseFailed
                    ? 'Parse failed (OCR saved)'
                    : ((hasRecord(result.response) && result.response.formatted_json.scientificName) || 'Done'));
            ui.results.appendChild(el('div', { class: ['result-item', !result.success ? 'error' : (parseFailed ? 'warning' : 'success')] },
                el('span', { class: 'result-item-name' }, result.name),
                el('span', { class: 'result-item-detail' }, String(detail)),
                result.success ? el('button', { type: 'button', class: 'link-button', onclick: () => openBatchItem(result) }, 'View') : null));
        };
        const finished = (i, response) => {
            const item = items[i];
            const fetchedName = item.url && typeof response.filename === 'string' && response.filename ? response.filename : null;
            if (response.engine_notice) notice = String(response.engine_notice);
            return {
                name: fetchedName || item.name, fileName: fetchedName || item.fileName || `image_${i + 1}`,
                source: item.source, success: true, response,
            };
        };
        const failed = (i, err) => ({
            name: items[i].name, fileName: items[i].fileName || `image_${i + 1}`, source: items[i].source,
            success: false, error: describeError(err),
        });

        const sendOptions = { timeoutMs: NO_TIMEOUT, signal: controller.signal };
        const fail = (i, err) => {
            if (!controller.signal.aborted) record(i, failed(i, err));
        };

        /**
         * Run every index in `todo` as a background job on the server. `send(i)` posts the
         * image with async=1 and resolves with {job}; `onDone(i, body)` gets its result.
         */
        async function pass(todo, send, onDone, { windowOverride = null } = {}) {
            let lookahead = 2;
            try {
                const capacity = await api.get('/v1/process/capacity', { timeoutMs: 15000 });
                if (capacity && Number.isInteger(capacity.lookahead) && capacity.lookahead > 0) lookahead = capacity.lookahead;
            } catch (_) {
                // keep the default
            }
            const windowSize = windowOverride ? windowOverride(lookahead) : (concurrency + lookahead);
            const jobs = new Map();     // job id -> index in items
            let cursor = 0;
            let sending = 0;
            let wake = null;
            const settle = (i, entry) => {
                const body = entry && entry.body;
                const ok = entry && entry.status >= 200 && entry.status < 300 && body && typeof body === 'object';
                if (!ok) {
                    const b = body && typeof body === 'object' ? body : {};
                    fail(i, new ApiError({ status: (entry && entry.status) || 0, code: b.error_code || null, error: b.error || null,
                        message: b.message || null, details: b.details || null, requestId: b.request_id || null }));
                    return;
                }
                try {
                    onDone(i, body);
                } catch (err) {
                    fail(i, err);
                }
            };
            const sendMore = () => {
                while (!controller.signal.aborted && cursor < todo.length
                        && sending < BATCH_UPLOADS && jobs.size + sending < windowSize) {
                    const i = todo[cursor];
                    cursor += 1;
                    sending += 1;
                    send(i).then((response) => {
                        if (!response || typeof response !== 'object') throw new Error('The server sent an empty response.');
                        if (typeof response.job === 'string') {
                            if (controller.signal.aborted) {
                                api.post('/v1/process/cancel', { ids: [response.job] }, { background: true }).catch(() => {});
                            } else {
                                jobs.set(response.job, i);
                            }
                        } else if (!controller.signal.aborted) {
                            onDone(i, response);
                        }
                    }).catch((err) => fail(i, err)).finally(() => {
                        sending -= 1;
                        sendMore();
                        if (wake) wake();
                    });
                }
            };
            sendMore();
            let misses = 0;
            while (!controller.signal.aborted && (cursor < todo.length || sending > 0 || jobs.size > 0)) {
                if (!jobs.size) {
                    await new Promise((resolve) => { wake = resolve; });
                    wake = null;
                    continue;
                }
                let got;
                try {
                    got = await api.post('/v1/process/results', { ids: [...jobs.keys()], wait_seconds: 2 },
                        { timeoutMs: 60000, signal: controller.signal, background: true });
                    misses = 0;
                } catch (err) {
                    if (controller.signal.aborted) break;
                    misses += 1;
                    if (misses >= 5) {
                        // The server stopped answering: record errors for every remaining image.
                        for (const i of jobs.values()) fail(i, err);
                        jobs.clear();
                        while (cursor < todo.length) {
                            fail(todo[cursor], err);
                            cursor += 1;
                        }
                        break;
                    }
                    await new Promise((resolve) => { setTimeout(resolve, 1000); });
                    continue;
                }
                for (const [id, entry] of Object.entries((got && got.done) || {})) {
                    if (!jobs.has(id)) continue;
                    const i = jobs.get(id);
                    jobs.delete(id);
                    settle(i, entry);
                }
                for (const id of (got && got.unknown) || []) {
                    if (!jobs.has(id)) continue;
                    const i = jobs.get(id);
                    jobs.delete(id);
                    fail(i, new Error('The server no longer has this image. It may have restarted.'));
                }
                sendMore();
            }
            if (controller.signal.aborted && (jobs.size || pendingStageTokens.size)) {
                api.post('/v1/process/cancel', {
                    ids: [...jobs.keys()],
                    stage_tokens: [...pendingStageTokens],
                }, { background: true }).catch(() => {});
                pendingStageTokens.clear();
            }
        }

        // Build JSON payload for /v1/process/finish from the active request fields.
        const finishPayload = (extra) => {
            const out = { engines: [...selection.ocr], async: true, ...extra };
            for (const [k, v] of fields) {
                if (k !== 'engines') out[k] = v;
            }
            return out;
        };

        // OpenRouter (cloud-only): simultaneous collage building and LLM calls.
        const onePass = () => pass(items.map((_, i) => i),
            (i) => api.postForm(items[i].file ? '/process' : '/process-url',
                formFor([...fields, ['async', '1'], ['compact', '1']], items[i]), sendOptions),
            (i, response) => record(i, finished(i, response)));

        // Local models with label collage: frontload the detector across all images as fast as
        // possible, unload the detector to free memory, then run the LLM pass(es).
        async function localFrontload() {
            const collageTokens = new Map();
            phase = 'Preparing labels';
            update();
            await pass(items.map((_, i) => i), (i) => api.postForm(items[i].file ? '/process' : '/process-url',
                formFor([...fields, ['stage', 'collage'], ['async', '1']], items[i]), sendOptions), (i, response) => {
                if (response.staged && response.stage_token) {
                    collageTokens.set(i, { token: response.stage_token, filename: response.filename });
                    pendingStageTokens.add(response.stage_token);
                    collaged += 1;
                    update();
                } else {
                    record(i, finished(i, response));
                }
            }, { windowOverride: (lookahead) => Math.max(4, lookahead * 2) });
            if (controller.signal.aborted || !collageTokens.size) return;

            // Unload the label detector before loading/running the local LLM.
            phase = 'Unloading detector';
            update();
            await api.post('/v1/detector/unload', {}, { background: true, timeoutMs: 15000 }).catch(() => {});
            if (controller.signal.aborted) return;

            if (staged) {
                const ocrTokens = new Map();
                phase = 'Reading labels';
                update();
                await pass([...collageTokens.keys()], (i) => api.post('/v1/process/finish',
                    finishPayload({ stage: 'ocr', stage_token: collageTokens.get(i).token }), sendOptions), (i, response) => {
                    pendingStageTokens.delete(collageTokens.get(i).token);
                    if (response.staged && response.stage_token) {
                        ocrTokens.set(i, { token: response.stage_token, filename: response.filename });
                        pendingStageTokens.add(response.stage_token);
                        read += 1;
                        update();
                    } else {
                        record(i, finished(i, response));
                    }
                });
                if (controller.signal.aborted || !ocrTokens.size) return;
                phase = 'Parsing';
                update();
                await pass([...ocrTokens.keys()], (i) => api.post('/v1/process/finish',
                    finishPayload({ stage: 'parse', stage_token: ocrTokens.get(i).token, compact: true }), sendOptions),
                    (i, response) => {
                        pendingStageTokens.delete(ocrTokens.get(i).token);
                        record(i, finished(i, response));
                    });
            } else {
                phase = 'Processing';
                update();
                await pass([...collageTokens.keys()], (i) => api.post('/v1/process/finish',
                    finishPayload({ stage: 'llm', stage_token: collageTokens.get(i).token, compact: true }), sendOptions),
                    (i, response) => {
                        pendingStageTokens.delete(collageTokens.get(i).token);
                        record(i, finished(i, response));
                    });
            }
        }

        // Local models without label collage (skip_label_collage / notebook_mode): unload any
        // loaded detector first, then run two passes (exclusive) or one pass.
        async function twoPassesNoCollage() {
            const tokens = new Map();
            phase = 'Reading labels';
            update();
            await pass(items.map((_, i) => i), (i) => api.postForm(items[i].file ? '/process' : '/process-url',
                formFor([...fields, ['stage', 'ocr'], ['async', '1']], items[i]), sendOptions), (i, response) => {
                if (response.staged && response.stage_token) {
                    tokens.set(i, { token: response.stage_token, filename: response.filename });
                    pendingStageTokens.add(response.stage_token);
                    read += 1;
                    update();
                } else {
                    record(i, finished(i, response));     // already complete (nothing to parse)
                }
            });
            if (controller.signal.aborted) return;
            phase = 'Parsing';
            update();
            await pass([...tokens.keys()], (i) => api.post('/v1/process/finish',
                finishPayload({ stage: 'parse', stage_token: tokens.get(i).token, compact: true }), sendOptions),
                (i, response) => {
                    pendingStageTokens.delete(tokens.get(i).token);
                    record(i, finished(i, response));
                });
        }

        try {
            if (frontload) {
                await localFrontload();
            } else {
                if (usesLocal) {
                    await api.post('/v1/detector/unload', {}, { background: true, timeoutMs: 15000 }).catch(() => {});
                }
                if (staged) await twoPassesNoCollage();
                else await onePass();
            }
        } finally {
            stopWatching();
            stageLine = '';
            showStage();
            ui.stop.hidden = true;
            update();
            if (notice) ui.results.prepend(el('div', { class: 'notice notice-demo', role: 'alert' }, icon('alert', { size: 20 }), el('span', null, notice)));
            const summary = await finishOutput(batch);
            batchFinishedLinks(ui, summary, batch);
            setBusy(false);
        }
    }

    // Batch URLs
    const urlBatch = batchUi('batchUrl');
    const urlListInput = el('input', { type: 'file', id: 'batchUrlFileInput', accept: '.txt,.csv,text/plain,text/csv' });
    const urlColumn = el('input', { type: 'text', id: 'csvUrlColumn', value: 'url' });
    const urlColumnGroup = el('div', { class: 'form-group', hidden: true }, el('label', { for: 'csvUrlColumn' }, 'CSV URL column'), urlColumn);
    const urlListPreview = el('div', { class: 'file-list' });
    const urlRailBadge = el('span', { class: 'step4-rail-badge', hidden: true });
    let urlItems = [];
    let urlSelectedIndex = 0;
    let urlListSeq = 0;

    function selectUrlListIndex(idx, { preview = true } = {}) {
        if (!urlItems.length) {
            urlSelectedIndex = 0;
            if (preview && activeInputTab === 'batchUrls') showPreviewEmpty('Select a .txt or .csv URL list');
            return;
        }
        urlSelectedIndex = (idx + urlItems.length) % urlItems.length;
        for (const row of urlListPreview.querySelectorAll('.file-list-row')) {
            row.classList.toggle('is-selected', Number(row.dataset.index) === urlSelectedIndex);
        }
        if (preview && activeInputTab === 'batchUrls') {
            const item = urlItems[urlSelectedIndex];
            const nav = urlItems.length > 1
                ? previewStepper(urlSelectedIndex, urlItems.length, (delta) => selectUrlListIndex(urlSelectedIndex + delta))
                : null;
            showRemoteUrlPreview(item.url, { label: item.fileName || item.url, nav });
        }
    }

    function renderUrlListRows(skipped = 0) {
        const shown = urlItems.slice(0, 50);
        replace(urlListPreview,
            el('div', { class: 'file-list-head' }, el('strong', null, `${urlItems.length} URL${urlItems.length === 1 ? '' : 's'} found`),
                skipped ? ` (${skipped} line${skipped === 1 ? '' : 's'} skipped)` : ''),
            shown.map((item, i) => el('button', {
                type: 'button',
                class: ['file-list-row', i === urlSelectedIndex ? 'is-selected' : ''],
                dataset: { index: String(i) },
                onclick: () => selectUrlListIndex(i),
            }, item.fileName ? el('strong', null, item.fileName) : null, item.fileName ? ' — ' : '', item.url)),
            urlItems.length > shown.length ? el('div', { class: 'file-list-more' }, `… and ${urlItems.length - shown.length} more`) : null);
    }

    async function readUrlList() {
        const seq = urlListSeq += 1;
        urlItems = [];
        urlSelectedIndex = 0;
        urlRailBadge.hidden = true;
        clear(urlListPreview);
        const file = urlListInput.files[0];
        urlColumnGroup.hidden = !(file && file.name.toLowerCase().endsWith('.csv'));
        updateRunActionBar();
        if (!file) {
            if (activeInputTab === 'batchUrls') showPreviewEmpty('Select a .txt or .csv URL list');
            return;
        }
        try {
            const text = await file.text();
            let urls;
            if (/\.csv$/i.test(file.name)) {
                const { headers, records } = parseCsv(text);
                let column = urlColumn.value.trim() || 'url';
                if (!headers.includes(column)) {
                    const guess = headers.find((h) => /url|link|image/i.test(h));
                    if (!guess) throw new Error(`Column "${column}" was not found. Columns in this file: ${headers.join(', ') || 'none'}.`);
                    column = guess;
                    urlColumn.value = guess;
                }
                urls = records.map((r) => (r[column] || '').trim());
            } else {
                urls = text.split(/\r?\n/).map((line) => line.trim());
            }
            const valid = urls.filter((u) => u && isHttpUrl(u));
            const skipped = urls.filter((u) => u && !isHttpUrl(u)).length;
            // One request names the whole list. If it fails, each row shows its URL until its image is fetched.
            let names = new Map();
            try {
                names = await namesForUrls([...new Set(valid)]);
            } catch (_) {
                names = new Map();
            }
            if (seq !== urlListSeq) return; // another list was chosen meanwhile
            urlItems = valid.map((url) => ({ name: names.get(url) || url, fileName: names.get(url) || null, source: url, url }));
            urlRailBadge.textContent = String(urlItems.length);
            urlRailBadge.hidden = !urlItems.length;
            renderUrlListRows(skipped);
            updateRunActionBar();
            selectUrlListIndex(0);
        } catch (err) {
            if (seq !== urlListSeq) return;
            inlineError(urlListPreview, err, { title: 'The list could not be read', compact: true });
        }
    }
    urlListInput.addEventListener('change', readUrlList);
    urlColumn.addEventListener('change', readUrlList);
    const batchUrlPanel = el('div', { class: 'step4-pane-body' },
        el('div', { class: 'form-group' }, el('label', { for: 'batchUrlFileInput' }, 'URL file (.txt or .csv)', infoTip('One URL per line (.txt), or a column of URLs (.csv).')),
            urlListInput, urlListPreview),
        urlColumnGroup);

    // Batch folder
    const folderBatch = batchUi('batchFolder');
    const folderInput = el('input', { type: 'file', id: 'imageFolderInput', multiple: true, webkitdirectory: true, 'aria-label': 'Choose a folder of images' });
    const folderList = el('div', { class: 'file-list' });
    const folderRailBadge = el('span', { class: 'step4-rail-badge', hidden: true });
    let folderFiles = [];
    let folderSelectedIndex = 0;

    function selectFolderIndex(idx, { preview = true } = {}) {
        if (!folderFiles.length) {
            folderSelectedIndex = 0;
            if (preview && activeInputTab === 'batchFolder') showPreviewEmpty('Drop a folder or choose images');
            return;
        }
        folderSelectedIndex = (idx + folderFiles.length) % folderFiles.length;
        for (const row of folderList.querySelectorAll('.file-list-row')) {
            row.classList.toggle('is-selected', Number(row.dataset.index) === folderSelectedIndex);
        }
        if (preview && activeInputTab === 'batchFolder') {
            const nav = folderFiles.length > 1
                ? previewStepper(folderSelectedIndex, folderFiles.length, (delta) => selectFolderIndex(folderSelectedIndex + delta))
                : null;
            showLocalFilePreview(folderFiles[folderSelectedIndex], { nav });
        }
    }

    function setFolderFiles(files) {
        folderFiles = files.filter((f) => (f.type || '').startsWith('image/') || IMAGE_NAME_RE.test(f.name))
            .sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));
        folderSelectedIndex = 0;
        folderRailBadge.textContent = String(folderFiles.length);
        folderRailBadge.hidden = !folderFiles.length;
        const shown = folderFiles.slice(0, 50);
        replace(folderList,
            el('div', { class: 'file-list-head' }, el('strong', null, `${folderFiles.length} image${folderFiles.length === 1 ? '' : 's'} selected`)),
            shown.map((f, i) => el('button', {
                type: 'button',
                class: ['file-list-row', i === 0 ? 'is-selected' : ''],
                dataset: { index: String(i) },
                onclick: () => selectFolderIndex(i),
            }, f.name)),
            folderFiles.length > shown.length ? el('div', { class: 'file-list-more' }, `… and ${folderFiles.length - shown.length} more`) : null);
        updateRunActionBar();
        selectFolderIndex(0);
    }

    function readEntry(entryNode) {
        return new Promise((resolve) => {
            if (entryNode.isFile) {
                entryNode.file((f) => resolve([f]), () => resolve([]));
            } else if (entryNode.isDirectory) {
                const reader = entryNode.createReader();
                const all = [];
                const pump = () => reader.readEntries(async (batch) => {
                    if (!batch.length) {
                        resolve((await Promise.all(all.map(readEntry))).flat());
                        return;
                    }
                    all.push(...batch);
                    pump();
                }, () => resolve([]));
                pump();
            } else {
                resolve([]);
            }
        });
    }

    const dropZone = el('div', { class: 'folder-drop-zone', id: 'imageFolderDropZone' },
        el('p', null, 'Drop a folder or images here'), folderInput, folderList);
    folderInput.addEventListener('change', () => setFolderFiles([...folderInput.files]));
    for (const name of ['dragenter', 'dragover']) {
        dropZone.addEventListener(name, (ev) => {
            ev.preventDefault();
            dropZone.classList.add('drag-over');
        });
    }
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', async (ev) => {
        ev.preventDefault();
        dropZone.classList.remove('drag-over');
        const entries = [...(ev.dataTransfer.items || [])].map((i) => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null)).filter(Boolean);
        const files = entries.length ? (await Promise.all(entries.map(readEntry))).flat() : [...ev.dataTransfer.files];
        setFolderFiles(files);
    });
    const batchFolderPanel = el('div', { class: 'step4-pane-body' }, dropZone);

    // ---- 3-Pane Studio rail + panels + shared action bar
    const RAIL_GROUPS = [
        {
            heading: 'Single',
            tabs: [
                { id: 'url', label: 'Image URL', panel: urlPanel },
                { id: 'file', label: 'Local Image', panel: filePanel },
                { id: 'pdf', label: 'PDF Pages', panel: pdfPanel, badge: pdfRailBadge },
            ],
        },
        {
            heading: 'Batch',
            tabs: [
                { id: 'batchFolder', label: 'Folder', panel: batchFolderPanel, badge: folderRailBadge },
                { id: 'batchUrls', label: 'URL List', panel: batchUrlPanel, badge: urlRailBadge },
            ],
        },
    ];
    const ALL_INPUT_TABS = RAIL_GROUPS.flatMap((g) => g.tabs);
    let activeInputTab = prefs.get('inputTab', 'url');
    if (!ALL_INPUT_TABS.some((t) => t.id === activeInputTab)) activeInputTab = 'url';

    const step4RunBtn = runButton('Run', () => {
        if (activeInputTab === 'url') {
            triggerUrlRun();
        } else if (activeInputTab === 'file') {
            const file = singleImageFile || fileInput.files[0];
            if (!file) {
                toast('Select an image first.', 'warning');
                return;
            }
            runSingle({ file }, file.name, NO_TIMEOUT);
        } else if (activeInputTab === 'pdf') {
            const file = pdfFile || pdfInput.files[0];
            if (!file) {
                toast('Select a PDF first.', 'warning');
                return;
            }
            runSingle({ file }, file.name, NO_TIMEOUT);
        } else if (activeInputTab === 'batchUrls') {
            if (!urlItems.length) {
                toast('Select a URL file first.', 'warning');
                return;
            }
            runBatch(urlItems, urlBatch, 'urls');
        } else if (activeInputTab === 'batchFolder') {
            if (!folderFiles.length) {
                toast('Select a folder first.', 'warning');
                return;
            }
            runBatch(folderFiles.map((file) => ({ name: file.name, fileName: file.name, source: file.webkitRelativePath || file.name, file })), folderBatch, 'folder');
        }
    });
    step4RunBtn.id = 'step4RunBtn';

    function updateRunActionBar() {
        const isFolder = activeInputTab === 'batchFolder';
        const isUrls = activeInputTab === 'batchUrls';
        folderBatch.parallelWrap.hidden = !isFolder;
        urlBatch.parallelWrap.hidden = !isUrls;
        folderBatch.outputWrap.hidden = !isFolder;
        urlBatch.outputWrap.hidden = !isUrls;
        if (isFolder && folderFiles.length) step4RunBtn.textContent = `Run ${folderFiles.length} image${folderFiles.length === 1 ? '' : 's'}`;
        else if (isUrls && urlItems.length) step4RunBtn.textContent = `Run ${urlItems.length} URL${urlItems.length === 1 ? '' : 's'}`;
        else if (activeInputTab === 'pdf' && pdfPageCount > 1) step4RunBtn.textContent = `Run ${pdfPageCount} pages`;
        else step4RunBtn.textContent = 'Run';
    }

    function syncPreviewForActiveTab() {
        if (activeInputTab === 'url') {
            const val = urlInput.value.trim();
            if (isHttpUrl(val)) showRemoteUrlPreview(val);
            else showPreviewEmpty('Paste an image URL to preview');
        } else if (activeInputTab === 'file') {
            const f = singleImageFile || fileInput.files[0] || null;
            if (f) showLocalFilePreview(f);
            else showPreviewEmpty('Choose or drop an image');
        } else if (activeInputTab === 'pdf') {
            const f = pdfFile || pdfInput.files[0] || null;
            if (f) previewPdfPage(pdfPageIndex);
            else showPreviewEmpty('Choose a PDF document');
        } else if (activeInputTab === 'batchFolder') {
            selectFolderIndex(folderSelectedIndex, { preview: true });
        } else if (activeInputTab === 'batchUrls') {
            selectUrlListIndex(urlSelectedIndex, { preview: true });
        }
    }

    const railButtons = new Map();
    const tabPanels = new Map();
    const rail = el('div', { class: 'tabs step4-rail', role: 'tablist', 'aria-label': 'Image source', 'aria-orientation': 'vertical' });
    const centerHost = el('div', { class: 'step4-center' });

    function activateInputTab(id, { focus = false } = {}) {
        if (!railButtons.has(id)) return;
        activeInputTab = id;
        prefs.set('inputTab', id);
        for (const [tid, btn] of railButtons) {
            const on = tid === id;
            btn.classList.toggle('active', on);
            btn.setAttribute('aria-selected', String(on));
            btn.tabIndex = on ? 0 : -1;
            const tp = tabPanels.get(tid);
            if (tp) tp.hidden = !on;
        }
        if (focus) railButtons.get(id).focus();
        updateRunActionBar();
        syncPreviewForActiveTab();
    }

    for (const group of RAIL_GROUPS) {
        rail.appendChild(el('div', { class: 'step4-rail-label' }, group.heading));
        for (const t of group.tabs) {
            const btnId = `step4-tab-${t.id}`;
            const panelId = `step4-panel-${t.id}`;
            const btn = el('button', {
                type: 'button',
                role: 'tab',
                id: btnId,
                class: 'step4-rail-btn',
                'aria-controls': panelId,
                'aria-selected': 'false',
                dataset: { tab: t.id },
                onclick: () => activateInputTab(t.id),
            }, el('span', null, t.label), t.badge || null);
            btn.addEventListener('keydown', (ev) => {
                const keys = ALL_INPUT_TABS.map((x) => x.id);
                const i = keys.indexOf(t.id);
                if (ev.key === 'ArrowDown' || ev.key === 'ArrowRight') { ev.preventDefault(); activateInputTab(keys[(i + 1) % keys.length], { focus: true }); }
                else if (ev.key === 'ArrowUp' || ev.key === 'ArrowLeft') { ev.preventDefault(); activateInputTab(keys[(i - 1 + keys.length) % keys.length], { focus: true }); }
                else if (ev.key === 'Home') { ev.preventDefault(); activateInputTab(keys[0], { focus: true }); }
                else if (ev.key === 'End') { ev.preventDefault(); activateInputTab(keys[keys.length - 1], { focus: true }); }
            });
            const tp = el('div', { role: 'tabpanel', id: panelId, 'aria-labelledby': btnId, class: 'tab-content step4-tabpanel', hidden: true }, t.panel);
            railButtons.set(t.id, btn);
            tabPanels.set(t.id, tp);
            rail.appendChild(btn);
            centerHost.appendChild(tp);
        }
    }

    const step4ActionBar = el('div', { class: 'step4-actionbar' },
        el('div', { class: 'step4-actionbar-save' },
            el('span', { class: 'step4-save-label' }, 'Save to:'),
            outputDirShort,
            outputDrawerBtn,
            outputOpenBarHost),
        el('div', { class: 'step4-actionbar-run' },
            folderBatch.parallelWrap,
            urlBatch.parallelWrap,
            step4RunBtn));

    const step4BatchArea = el('div', { class: 'step4-batch-area' },
        folderBatch.outputWrap,
        urlBatch.outputWrap);

    const step4 = step(4, 'Input',
        el('div', { class: 'step4-studio' }, rail, centerHost, previewPane),
        step4ActionBar,
        outputBar,
        outputSaved,
        step4BatchArea);

    activateInputTab(activeInputTab);

    // ------------------------------------------------------------ assemble
    replace(panel, step1.node, step2.node, step3.node, step4.node, step5.node);
    on('models-changed', loadModels);
    // A finished download adds a model to the pickers.
    on('job-finished', (job) => {
        if (job && job.kind === 'model_download' && job.state === 'done') loadModels();
    });
    on('engine-changed', () => {
        loadEngineInfo();
        loadModels();
    });
    on('prompts-changed', loadPrompts);
    on('use-prompt', ({ name }) => {
        promptName = name;
        prefs.set('prompt', name);
        if (prompts.some((p) => p.name === name)) renderPrompts();
        else loadPrompts();
    });
    await Promise.all([loadModels(), loadEnrichment(), loadPrompts(), loadEngineInfo()]);
    panel.dataset.state = 'ready';

    return {
        show() {
            map.resize();
        },
    };
}
