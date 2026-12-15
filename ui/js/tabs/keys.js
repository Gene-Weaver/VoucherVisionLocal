// Keys tab: services in a rail on the left, the selected service's form in the
// middle, and its instructions on the right, one step at a time. Key values are
// write-only: they go from the input straight into one request and are never
// kept in a variable that outlives it, in web storage, or in the DOM after saving.
//
// The mark beside each service: a green check when its key is saved and working,
// an orange dot when it is saved and not working, a gray dot when the service is not used. A saved
// key that has not been checked since the app started is checked once here.

import { api, inlineError, toast, toastError } from '../api.js';
import { el, icon, infoTip, replace, stateBox, badge, externalLink, confirmDialog, fmtDateTime } from '../dom.js';
import { emit, on, getAppInfo } from '../state.js';
import { mountGoogleSignIn } from '../google_signin.js';
import { KEY_GUIDES, guideImage } from '../key_guides.js';

const GROUPS = [
    ['model_provider', 'AI models'],
    ['enrichment', 'Enrichment'],
    ['downloads', 'Downloads'],
];
const TEST_KIND = { ok: 'good', invalid_key: 'bad', not_configured: 'warn', network_error: 'warn', error: 'bad' };
const TEST_LABEL = { ok: 'Working', invalid_key: 'Invalid', not_configured: 'Not set', network_error: 'Offline', error: 'Failed' };

export async function mount(panel) {
    const info = getAppInfo() || {};
    const privateFile = (info.paths && info.paths.private_file) || 'PRIVATE.yaml';
    const body = el('div');
    const cards = new Map();        // provider id -> {node, get, set, test}
    const rail = el('div', { class: 'keys-rail', role: 'tablist', 'aria-label': 'Services', 'aria-orientation': 'vertical' });
    const center = el('div', { class: 'keys-center', role: 'tabpanel' });
    const guide = el('div', { class: 'keys-guide' });
    const guideStep = new Map();    // provider id -> step shown
    const checking = new Set();     // provider ids being checked right now
    let providers = [];
    let selected = null;

    /** 'ok' (saved and working), 'warn' (saved, not working), 'checking', or 'off' (not used). */
    function dotState(p) {
        if (!p.configured) return 'off';
        if (checking.has(p.id)) return 'checking';
        if (!p.last_test) return 'checking';
        return p.last_test.ok ? 'ok' : 'warn';
    }
    const DOT_LABEL = { ok: 'working', warn: 'saved, but not working', checking: 'being checked', off: 'not used' };

    function renderRail() {
        const known = new Set(GROUPS.map(([role]) => role));
        replace(rail, [...GROUPS, ['', 'Other']].map(([role, title]) => {
            const list = providers.filter((p) => (role ? p.role === role : !known.has(p.role)));
            if (!list.length) return null;
            return [el('h4', null, title), list.map((p) => {
                const state = dotState(p);
                return el('button', {
                    type: 'button', role: 'tab', class: ['keys-rail-btn', p.id === selected ? 'active' : ''], 'aria-selected': String(p.id === selected),
                    title: `${p.label}: ${DOT_LABEL[state]}`, onclick: () => select(p.id),
                }, state === 'ok'
                    ? el('span', { class: 'keys-mark is-ok', 'aria-hidden': 'true' }, icon('check', { size: 15 }))
                    : el('span', { class: `keys-dot is-${state}`, 'aria-hidden': 'true' }),
                el('span', { class: 'keys-rail-label' }, p.label),
                el('span', { class: 'visually-hidden' }, `, ${DOT_LABEL[state]}`));
            })];
        }));
    }

    /** `**bold**` and `` `code` `` in a guide paragraph. */
    function rich(text) {
        return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).map((part) => {
            if (part.startsWith('**')) return el('strong', null, part.slice(2, -2));
            if (part.startsWith('`')) return el('code', null, part.slice(1, -1));
            return part;
        });
    }

    function renderGuide() {
        const p = providers.find((x) => x.id === selected);
        const steps = (p && KEY_GUIDES[p.id]) || [];
        guide.hidden = !steps.length;
        if (!steps.length) return;
        const at = Math.max(0, Math.min(steps.length - 1, guideStep.get(p.id) || 0));
        const step = steps[at];
        const go = (i) => { guideStep.set(p.id, Math.max(0, Math.min(steps.length - 1, i))); renderGuide(); };
        let image = null;
        if (step.img) {
            image = el('img', { class: 'keys-shot', src: guideImage(step.img), alt: '', loading: 'lazy' });
            // A screenshot that has not been added yet is simply left out.
            image.addEventListener('error', () => image.remove());
            image.addEventListener('click', () => {
                const zoom = el('div', { class: 'keys-zoom', role: 'dialog', 'aria-label': 'Screenshot', onclick: () => zoom.remove() }, el('img', { src: image.src, alt: '' }));
                document.body.appendChild(zoom);
            });
        }
        replace(guide,
            el('div', { class: 'keys-guide-head' }, el('span', { class: 'keys-step-num' }, String(at + 1)), el('span', { class: 'keys-step-title' }, step.title),
                el('span', { class: 'spacer' }), el('span', { class: `keys-where is-${step.where}` }, step.where === 'app' ? 'In this app' : 'On the web')),
            el('div', { class: 'keys-guide-body' },
                step.text.split('\n\n').map((para) => el('p', null, rich(para))),
                step.link ? el('p', null, externalLink(step.link[0], step.link[1])) : null,
                image),
            el('div', { class: 'keys-guide-foot' },
                el('button', { type: 'button', class: 'button-secondary button-small', disabled: at === 0, onclick: () => go(at - 1) }, '‹ Back'),
                el('div', { class: 'keys-pips' }, steps.map((x, i) => el('button', {
                    type: 'button', class: ['keys-pip', i <= at ? 'on' : ''], title: `${i + 1}. ${x.title}`, 'aria-label': `Step ${i + 1}: ${x.title}`, onclick: () => go(i) }))),
                el('span', { class: 'keys-count' }, `${at + 1} of ${steps.length}`),
                el('button', { type: 'button', class: 'button button-small', disabled: at === steps.length - 1, onclick: () => go(at + 1) }, 'Next ›')));
    }

    function select(id) {
        if (!cards.has(id)) return;
        selected = id;
        replace(center, cards.get(id).node);
        renderRail();
        renderGuide();
    }

    /** Check every saved key that has no result yet (once each; these requests are free). */
    function checkUntested() {
        for (const p of providers) {
            if (p.configured && !p.last_test && !checking.has(p.id) && cards.has(p.id)) cards.get(p.id).test({ quiet: true });
        }
    }

    function keyCard(initial) {
        const card = el('section', { class: 'key-card keys-form', id: `key-card-${initial.id}`, tabindex: '-1', 'aria-label': initial.label });
        let provider = initial;
        let busy = null;
        const changed = () => {
            providers = providers.map((p) => (p.id === provider.id ? provider : p));
            renderRail();
        };
        // The Google sign-in block (Vertex AI) is made once and kept across re-renders.
        const signInHost = initial.kind === 'vertex' ? el('div') : null;
        if (signInHost) mountGoogleSignIn(signInHost);

        function render() {
            const p = provider;
            const inputs = [];
            const singleField = (p.fields || []).length === 1;
            const fieldNodes = (p.fields || []).map((f) => {
                const id = `key-${p.id}-${f.name}`;
                const input = el('input', {
                    type: f.secret === false ? 'text' : 'password', id, name: f.name, placeholder: f.placeholder || 'Paste key…',
                    autocomplete: 'off', spellcheck: 'false', autocapitalize: 'off', disabled: Boolean(busy),
                    'aria-label': f.label || f.name,
                });
                if (f.secret === false) {
                    // Not a secret (a project ID): the saved value is shown in the box, and there is nothing to hide.
                    input.dataset.secret = 'no';
                    if (f.saved && f.masked) input.value = f.masked;
                }
                inputs.push(input);
                const toggle = el('button', { type: 'button', class: 'icon-button', 'aria-label': 'Show', 'aria-pressed': 'false', title: 'Show/hide' }, icon('eye', { size: 16 }));
                toggle.addEventListener('click', () => {
                    const show = input.type === 'password';
                    input.type = show ? 'text' : 'password';
                    toggle.setAttribute('aria-pressed', String(show));
                    toggle.setAttribute('aria-label', show ? 'Hide' : 'Show');
                    replace(toggle, icon(show ? 'eyeOff' : 'eye', { size: 16 }));
                });
                input.addEventListener('keydown', (ev) => {
                    if (ev.key === 'Enter') save();
                });
                return el('div', { class: 'key-field', 'data-optional': f.optional ? 'yes' : null },
                    singleField ? null : el('label', { for: id }, f.label || f.name,
                        f.saved ? badge('Saved', 'good') : badge('Not set', 'neutral'),
                        f.saved && f.masked && f.secret !== false ? el('span', { class: 'key-mask' }, f.masked) : null),
                    el('div', { class: 'key-input-row' }, input, f.secret === false ? null : toggle));
            });
            const anySaved = (p.fields || []).some((f) => f.saved);
            const firstMasked = ((p.fields || []).find((f) => f.saved && f.masked && f.secret !== false) || {}).masked;

            async function save() {
                const fields = {};
                for (const input of inputs) {
                    if (input.value.trim()) fields[input.name] = input.value.trim();
                    if (input.dataset.secret !== 'no') {
                        input.value = '';
                        input.type = 'password';
                    }
                }
                if (!Object.keys(fields).length) {
                    toast('Paste a key first.', 'warning');
                    return;
                }
                await act('save', () => api.put(`/v1/keys/${encodeURIComponent(p.id)}`, { fields }), 'Saved.');
            }

            async function remove() {
                const yes = await confirmDialog({ title: `Remove ${p.label} key?`, message: 'Deletes the saved key from this computer.', confirmLabel: 'Remove', danger: true });
                if (yes) await act('remove', () => api.del(`/v1/keys/${encodeURIComponent(p.id)}`), 'Removed.');
            }

            const test = () => runTest();

            const optionalNodes = fieldNodes.filter((node) => node.dataset.optional === 'yes');
            const keySaved = (p.fields || []).some((f) => f.optional && f.saved);

            /** Fields a credential works without, behind a fold. */
            function optionalFold() {
                return optionalNodes.length
                    ? el('details', { class: 'key-optional', open: keySaved || null }, el('summary', null, 'More options'), optionalNodes) : null;
            }

            /** Google Vertex AI: two methods of signing in, side by side in meaning and both always in view. */
            function methods() {
                return el('div', { class: 'key-methods' },
                    el('div', { class: 'key-methods-title' }, 'Sign in with one of two methods'),
                    el('div', { class: 'key-method' },
                        el('div', { class: 'key-method-head' }, el('span', { class: 'key-method-tag' }, 'Method 1'), 'Sign in with Google',
                            keySaved ? null : badge('Recommended', 'neutral')),
                        signInHost),
                    el('div', { class: 'key-method-or', 'aria-hidden': 'true' }, el('span', null, 'or')),
                    el('div', { class: 'key-method' },
                        el('div', { class: 'key-method-head' }, el('span', { class: 'key-method-tag' }, 'Method 2'), 'Service account key',
                            keySaved ? badge('In use', 'good') : null),
                        el('p', { class: 'key-method-note' }, keySaved
                            ? 'A key is saved, so it is used instead of the Google sign-in. Remove it to go back to signing in.'
                            : 'For computers where the Google sign-in is blocked. Paste the JSON key file\u2019s contents, or its full path, then click Save.'),
                        optionalNodes.map((node) => {
                            const label = node.querySelector('label');
                            if (label) label.hidden = true;      // the heading above already names it
                            return node;
                        })));
            }

            const t = p.last_test;
            replace(card,
                el('div', { class: 'card-header' }, el('h3', null, p.label),
                    p.configured ? badge('Saved', 'good') : badge('Not set', 'neutral'),
                    firstMasked ? el('span', { class: 'key-mask-inline' }, firstMasked) : null,
                    el('span', { class: 'spacer' }),
                    p.sends_images
                        ? el('span', { class: 'sends-note is-remote privacy-badge-tip' }, icon('cloud', { size: 14 }), 'Cloud', infoTip('Images are sent to this provider when used.', 'end'))
                        : el('span', { class: 'sends-note is-local privacy-badge-tip' }, icon('shield', { size: 14 }), 'No images', infoTip('Never receives your specimen images.', 'end'))),
                p.purpose ? el('p', { class: 'key-purpose' }, p.purpose) : null,
                fieldNodes.filter((node) => node.dataset.optional !== 'yes'),
                signInHost ? methods() : optionalFold(),
                el('div', { class: 'key-actions' },
                    el('button', { type: 'button', class: 'button', disabled: Boolean(busy), onclick: save }, busy === 'save' ? 'Saving…' : 'Save'),
                    el('button', { type: 'button', class: 'button-secondary', disabled: Boolean(busy) || !p.configured, onclick: test }, busy === 'test' ? 'Testing…' : 'Test'),
                    el('button', { type: 'button', class: 'button-secondary button-danger', disabled: Boolean(busy) || !anySaved, onclick: remove }, icon('trash', { size: 14 }), 'Remove')),
                t ? el('div', { class: 'key-test', role: 'status' },
                    badge(TEST_LABEL[t.status] || (t.ok ? 'Working' : 'Failed'), TEST_KIND[t.status] || (t.ok ? 'good' : 'bad')),
                    t.message ? el('span', null, t.message) : null,
                    t.tested_at ? el('span', { class: 'key-test-time' }, fmtDateTime(t.tested_at)) : null) : null);
        }

        async function runTest({ quiet = false } = {}) {
            if (checking.has(provider.id)) return;
            checking.add(provider.id);
            if (!quiet) busy = 'test';
            render();
            renderRail();
            try {
                const result = await api.post(`/v1/keys/${encodeURIComponent(provider.id)}/test`, {}, { timeoutMs: 30000 });
                provider = { ...provider, last_test: result };
            } catch (err) {
                if (!quiet) toastError(err, `${provider.label} test`);
                // Not reachable: the key is there but cannot be shown as working.
                provider = { ...provider, last_test: { ok: false, status: 'network_error', message: 'The check could not be run.', tested_at: null } };
            } finally {
                checking.delete(provider.id);
                busy = null;
                render();
                changed();
            }
        }

        async function act(kind, call, doneMessage) {
            busy = kind;
            render();
            try {
                const updated = await call();
                if (updated && updated.id) provider = updated;
                toast(doneMessage, 'success');
                changed();
                quietUntil = Date.now() + 1500;         // our own change: no need to read the list again
                emit('providers-changed');
                emit('models-changed');
            } catch (err) {
                toastError(err, provider.label);
            } finally {
                busy = null;
                render();
            }
            // A key that was just saved is checked straight away, so its dot shows whether it works.
            if (provider.configured && !provider.last_test) runTest({ quiet: true });
        }

        render();
        return {
            node: card,
            get: () => provider,
            set: (next) => { provider = next; render(); },
            test: runTest,
        };
    }

    let quietUntil = 0;
    /** Read the list again after something changed elsewhere (a Google sign-in, the Setup page). */
    async function refresh() {
        if (Date.now() < quietUntil || !providers.length) return;
        try {
            const data = await api.get('/v1/providers');
            for (const fresh of (data && data.providers) || []) {
                const card = cards.get(fresh.id);
                if (!card) continue;
                const before = card.get();
                // Keep a result this page already has, unless the service forgot it (the key changed).
                card.set(fresh.id === 'vertex' ? { ...fresh, last_test: null } : { ...fresh, last_test: fresh.last_test || (fresh.configured ? before.last_test : null) });
            }
            providers = providers.map((p) => (cards.has(p.id) ? cards.get(p.id).get() : p));
            renderRail();
            checkUntested();
        } catch (_) {
            // The page keeps what it has.
        }
    }

    async function load() {
        panel.dataset.state = 'loading';
        replace(body, stateBox('loading', 'Loading keys…'));
        cards.clear();
        try {
            const data = await api.get('/v1/providers');
            providers = (data && data.providers) || [];
            if (!providers.length) {
                replace(body, stateBox('empty', 'No services are listed'));
            } else {
                for (const p of providers) cards.set(p.id, keyCard(p));
                replace(body, el('div', { class: 'keys-studio' }, rail, center, guide));
                // Open on the first service in use, else the first one listed.
                select(selected && cards.has(selected) ? selected : (providers.find((p) => p.configured) || providers[0]).id);
                checkUntested();
            }
            panel.dataset.state = 'ready';
        } catch (err) {
            inlineError(body, err, { title: 'Keys could not be loaded', retry: load });
            panel.dataset.state = 'error';
        }
    }

    replace(panel,
        el('div', { class: 'keys-privacy' }, icon('shield', { size: 22 }),
            el('div', null,
                el('p', null,
                    el('strong', null, 'Keys stay on this computer.'),
                    ' All keys are optional.',
                    infoTip(`Saved locally in ${privateFile}. Saved keys aren't shown again—paste a new key to replace.`, 'start')))),
        body);
    await load();
    on('providers-changed', refresh);

    return {
        show(target) {
            if (target && cards.has(target)) {
                select(target);
                cards.get(target).node.focus({ preventScroll: true });
            }
        },
    };
}
