// "Direct models" on the Models tab: models run with the user's own provider key
// (docs/API.md section 19). One card per provider. The list comes from the
// provider itself, so nothing here names a model. Models added here appear in
// the OCR and parsing pickers on the VVL tab.

import { api, inlineError, toastError } from '../api.js';
import { el, icon, infoTip, replace, stateBox, badge } from '../dom.js';
import { emit, gotoTab } from '../state.js';

const FIRST_ROWS = 8;
const MORE_ROWS = 12;
const NEW_MONTHS = 2;

const usd = (v) => {
    if (v === 0) return 'Free';
    if (v < 0.01) return '<$0.01';
    if (v < 100) return `$${v.toFixed(2)}`;
    return `$${Math.round(v).toLocaleString('en-US')}`;
};
const perM = (v) => (v === 0 ? 'Free' : `$${v < 1 ? v.toFixed(3).replace(/0$/, '') : v.toFixed(2)}`);
const monthYear = (date) => (date
    ? new Date(`${date}T12:00:00`).toLocaleDateString('en-US', { month: 'short', year: 'numeric' }) : '');
const monthsSince = (date) => (date ? (Date.now() - new Date(`${date}T12:00:00`).getTime()) / (30.44 * 86400000) : null);

function dot(color) {
    const node = el('span', { class: 'org-dot' });
    // Set through the style object: the page's security policy refuses style="" attributes.
    if (color) node.style.setProperty('--owner', color);
    return node;
}

export function mountDirectModels(host) {
    let providers = null;                 // direct providers from GET /v1/models
    let loading = null;
    const view = new Map();               // provider id -> {q, all, limit}
    const refreshing = new Set();
    const mine = el('div', { class: 'org-mine' });
    const cards = el('div');

    const viewOf = (id) => {
        if (!view.has(id)) view.set(id, { q: '', all: false, limit: FIRST_ROWS });
        return view.get(id);
    };
    const usable = (p) => Array.isArray(p.available);
    const short = (p) => p.label.split(' ')[0];

    function rowsOf(p) {
        const v = viewOf(p.id);
        const needle = v.q.trim().toLowerCase();
        return p.available
            .filter((m) => (v.all || !m.hidden) && (!needle || m.id.toLowerCase().includes(needle) || String(m.label || '').toLowerCase().includes(needle)))
            // Newest first; a provider that gives no dates is ordered by name, higher version numbers first.
            .sort((a, b) => (b.added || '').localeCompare(a.added || '')
                || (a.added ? a.id.localeCompare(b.id) : b.id.localeCompare(a.id, 'en', { numeric: true })));
    }

    function accept(entry) {
        providers = providers.map((p) => (p.id === entry.id ? entry : p));
    }

    // One change at a time, so two quick clicks cannot overwrite each other.
    let queue = Promise.resolve();
    function change(p, body) {
        queue = queue.then(async () => {
            try {
                accept(await api.put(`/v1/providers/${encodeURIComponent(p.id)}/models`, body, { timeoutMs: 30000 }));
                render();
                emit('models-changed');
            } catch (err) {
                toastError(err, p.label);
            }
        });
        return queue;
    }

    async function refreshList(p, { quiet = false } = {}) {
        if (refreshing.has(p.id)) return;
        refreshing.add(p.id);
        render();
        try {
            accept(await api.post(`/v1/providers/${encodeURIComponent(p.id)}/models/refresh`, {}, { timeoutMs: 60000 }));
        } catch (err) {
            if (!quiet) toastError(err, p.label);
        } finally {
            refreshing.delete(p.id);
            render();
        }
    }

    function renderMine() {
        const pills = providers.filter(usable).flatMap((p) => p.models.map((m) => el('span', { class: 'org-pill' },
            dot(p.brand_color), m.label,
            el('button', { type: 'button', title: `Remove ${m.label}`, 'aria-label': `Remove ${m.label}`, onclick: () => change(p, { remove: [m.id] }) }, '×'))));
        replace(mine, el('span', { class: 'org-mine-title' }, 'In your model catalog'),
            pills.length ? pills : el('span', { class: 'help-text' }, 'Add a model below to use it for OCR or parsing.'));
    }

    function tags(m) {
        const age = monthsSince(m.added);
        return el('span', { class: 'org-tags' },
            age !== null && age < NEW_MONTHS ? el('span', { class: 'org-tag is-free' }, 'New') : null,
            m.vision === true ? el('span', { class: 'org-tag is-img' }, 'Vision') : null,
            m.vision === false ? el('span', { class: 'org-tag' }, 'Text') : null,
            m.structured_output ? el('span', { class: 'org-tag', title: 'Strict JSON output' }, 'JSON') : null,
            (m.thinking_levels || []).length ? el('span', { class: 'org-tag', title: `Reasoning levels: ${m.thinking_levels.join(', ')}` }, 'Reasoning') : null,
            m.hidden ? el('span', { class: 'org-tag' }, 'Hidden by default') : null,
            m.retires ? el('span', { class: 'org-tag dm-retires' }, `Retires ${monthYear(m.retires)}`) : null);
    }

    function costCells(m) {
        if (!m.cost_1k) return [el('td', { class: 'num org-sub' }, '—'), el('td', { class: 'num org-sub' }, '—')];
        const typical = m.cost_1k.ocr.typical + m.cost_1k.parse.typical;
        const high = m.cost_1k.ocr.high + m.cost_1k.parse.high;
        return [
            el('td', { class: 'num' }, el('b', null, usd(typical)), typical ? el('span', { class: 'org-sub' }, `–${usd(high)}`) : null),
            el('td', { class: 'num' }, `${perM(m.price_in)} · ${perM(m.price_out)}`),
        ];
    }

    function table(p, rows) {
        return el('div', { class: 'table-wrap' }, el('table', { class: 'data org-table dm-table' },
            el('thead', null, el('tr', null,
                el('th', null, ''), el('th', null, 'Model'), el('th', null, 'Added'), el('th', null, ''),
                el('th', { class: 'num' }, 'Est. / 1K', infoTip(`Estimated cost per 1,000 images for OCR plus parsing with this model (typical to long labels; excludes thinking). ${short(p)} does not report prices, so this uses the list price OpenRouter shows for the model of the same name. ${short(p)} bills your account directly.`, 'end')),
                el('th', { class: 'num' }, 'In · out / 1M'))),
            el('tbody', null, rows.map((m) => el('tr', { class: m.in_pickers ? 'is-added' : null },
                el('td', { class: 'nowrap' }, el('button', {
                    type: 'button', class: `org-add${m.in_pickers ? ' is-added' : ''}`,
                    onclick: () => change(p, m.in_pickers ? { remove: [m.id] } : { add: [m.id] }),
                }, m.in_pickers ? '✓ Added' : '+ Add')),
                el('td', null, m.label && m.label !== m.id
                    ? [el('div', { class: 'org-name' }, m.label), el('div', { class: 'dm-name dm-id' }, m.id)]
                    : el('span', { class: 'dm-name' }, m.id)),
                el('td', { class: 'nowrap org-sub' }, monthYear(m.added) || '—'),
                el('td', { class: 'nowrap' }, tags(m)),
                costCells(m))))));
    }

    function body(p) {
        if (!usable(p)) return el('div', { class: 'dm-note' }, 'Not available yet. Use OpenRouter for these models for now.');
        if (!p.configured) {
            return el('div', { class: 'dm-note' }, `Add your ${short(p)} key to see its models.`,
                el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => gotoTab('keys', p.id) }, 'Add key'));
        }
        if (refreshing.has(p.id) && !p.available.length) return el('div', { class: 'dm-note' }, 'Loading the model list…');
        if (p.models_state === 'error') {
            return el('div', { class: 'dm-note' }, icon('alert', { size: 16 }), p.models_error || 'The model list could not be loaded.',
                el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => refreshList(p) }, 'Try again'));
        }
        const v = viewOf(p.id);
        const rows = rowsOf(p);
        const hiddenCount = p.available.filter((m) => m.hidden).length;
        const search = el('input', {
            type: 'text', class: 'dm-search', placeholder: `Search ${short(p)} models…`, value: v.q, 'aria-label': `Search ${short(p)} models`,
            oninput: (e) => {
                v.q = e.target.value;
                v.limit = FIRST_ROWS;
                const at = e.target.selectionStart;
                render();
                const again = cards.querySelector(`[data-dm-search="${p.id}"]`);
                if (again) { again.focus(); again.setSelectionRange(at, at); }
            },
        });
        search.dataset.dmSearch = p.id;
        return [
            el('div', { class: 'dm-tools' }, search,
                hiddenCount ? el('label', { class: 'dm-check' },
                    el('input', { type: 'checkbox', checked: v.all, onchange: (e) => { v.all = e.target.checked; render(); } }),
                    `Show all ${p.available.length}`, infoTip('Also lists models that are hidden by default: dated copies, retired or deprecated models, and speech, image, and embedding models.')) : null,
                el('span', { class: 'dm-spacer' }),
                el('button', { type: 'button', class: 'link-button', disabled: refreshing.has(p.id), onclick: () => refreshList(p) },
                    refreshing.has(p.id) ? 'Refreshing…' : 'Refresh list')),
            rows.length ? table(p, rows.slice(0, v.limit)) : el('div', { class: 'dm-note' }, 'No models match.'),
            rows.length > v.limit ? el('button', { type: 'button', class: 'button-secondary button-small dm-more', onclick: () => { v.limit += MORE_ROWS; render(); } },
                `${rows.some((m) => m.added) ? 'Show older' : 'Show more'} (${rows.length - v.limit} more)`) : null,
        ];
    }

    function parallelControl(p) {
        const [min, max] = p.concurrency_range || [1, 32];
        const levels = [1, 2, 4, 8, 16, 32].filter((n) => n >= min && n <= max);
        return el('span', { class: 'org-conc' }, 'Parallel',
            infoTip(`Model requests sent to ${short(p)} at the same time during a batch. Lower it if ${short(p)} answers that the account is rate-limited.`),
            el('span', { class: 'org-seg', role: 'group', 'aria-label': 'Parallel requests' }, levels.map((n) =>
                el('button', { type: 'button', 'aria-pressed': String(n === p.concurrency), onclick: () => change(p, { concurrency: n }) }, String(n)))));
    }

    function card(p) {
        const node = el('div', { class: 'dm-card' },
            el('div', { class: 'dm-head' },
                el('h3', null, p.label),
                !usable(p) ? badge('Coming soon', 'neutral') : (p.configured ? badge('Key saved', 'good') : badge('No key', 'neutral')),
                el('span', { class: 'dm-spacer' }),
                usable(p) && p.configured && p.models_state === 'loaded'
                    ? el('span', { class: 'org-sub' }, `${p.available.filter((m) => !m.hidden).length} models`) : null,
                usable(p) && p.configured ? parallelControl(p) : null,
                usable(p) && p.configured
                    ? el('button', { type: 'button', class: 'link-button', onclick: () => gotoTab('keys', p.id) }, 'Manage key') : null),
            el('div', { class: 'dm-body' }, body(p)));
        if (p.brand_color) node.style.setProperty('--owner', p.brand_color);
        return node;
    }

    function render() {
        if (!providers) return;
        renderMine();
        replace(cards, providers.map(card));
    }

    function load({ quiet = false } = {}) {
        if (loading) return loading;
        loading = (async () => {
            if (!quiet || !providers) replace(host, stateBox('loading', 'Loading…'));
            try {
                const data = await api.get('/v1/models');
                // Providers that can run come first; the ones still to come are listed last.
                providers = ((data.api && data.api.providers) || []).filter((p) => p.kind !== 'openrouter')
                    .sort((a, b) => Number(usable(b)) - Number(usable(a)));
                replace(host, providers.length ? [mine, cards] : stateBox('empty', 'No providers are listed'));
                render();
                // A saved key whose list has not been fetched in this session: fetch it now.
                for (const p of providers) {
                    if (usable(p) && p.configured && p.models_state === 'not_loaded') refreshList(p, { quiet: true });
                }
            } catch (err) {
                inlineError(host, err, { title: 'Direct models could not be loaded', retry: () => load() });
            } finally {
                loading = null;
            }
        })();
        return loading;
    }

    return { load, loaded: () => Boolean(providers) };
}
