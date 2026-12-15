// "Sign in with Google" on the Google Vertex AI card of the Keys tab (docs/API.md
// section 23). Two steps: get Google's sign-in tool (once), then sign in through
// the browser. The app starts the tool and waits; nothing is typed in a terminal.

import { api, toastError, toast } from './api.js';
import { el, icon, infoTip, replace, badge, fmtBytes, openExternal } from './dom.js';
import { emit, on } from './state.js';
import { isActive, jobPercent, refreshJobs } from './jobs.js';

const POLL_MS = 1500;

export function mountGoogleSignIn(host) {
    let data = null;
    let timer = null;
    let busy = false;
    let opened = null;      // the sign-in address already opened in the browser

    const busyNow = () => Boolean(data && ((data.tool.job && isActive(data.tool.job)) || data.login.state === 'waiting'));

    function schedule() {
        clearTimeout(timer);
        if (busyNow() && host.isConnected) timer = setTimeout(load, POLL_MS);
    }

    async function load() {
        try {
            const before = data;
            data = await api.get('/v1/google/signin', { timeoutMs: 20000 });
            if (before && before.signed_in !== data.signed_in) emit('providers-changed');
            if (before && before.tool.job && isActive(before.tool.job) && !(data.tool.job && isActive(data.tool.job))) refreshJobs();
        } catch (err) {
            if (!data) replace(host, el('p', { class: 'help-text' }, 'The Google sign-in state could not be read.'));
        }
        render();
        schedule();
    }

    async function act(path, { done = null } = {}) {
        if (busy) return;
        busy = true;
        render();
        try {
            const answer = await api.post(path, {}, { timeoutMs: 60000 });
            if (answer && answer.tool) data = answer;
            if (done) toast(done, 'success');
            if (path.endsWith('install')) refreshJobs();
        } catch (err) {
            toastError(err, 'Google sign-in');
        } finally {
            busy = false;
            await load();
            emit('providers-changed');
        }
    }

    function step(number, title, state, body) {
        return el('div', { class: ['gs-step', state ? `is-${state}` : ''] },
            el('span', { class: 'gs-num' }, state === 'done' ? icon('check', { size: 14 }) : String(number)),
            el('div', { class: 'gs-main' }, el('div', { class: 'gs-title' }, title), body));
    }

    function toolStep() {
        const t = data.tool;
        const job = t.job;
        if (t.installed) {
            return step(1, 'Google sign-in tool', 'done', el('div', { class: 'gs-note' },
                t.source === 'app' ? `Installed (Google Cloud CLI ${t.version}).` : 'Using the Google Cloud CLI already on this computer.'));
        }
        if (job && isActive(job)) {
            return step(1, 'Google sign-in tool', 'working', el('div', { class: 'gs-note' },
                el('span', { class: 'spinner spinner-small', 'aria-hidden': 'true' }),
                job.state === 'verifying' ? ' Checking and unpacking…' : ` Downloading… ${jobPercent(job)}%`));
        }
        if (!t.can_download) {
            return step(1, 'Google sign-in tool', 'todo', el('div', { class: 'gs-note' },
                'There is no download for this computer. Install the Google Cloud CLI from Google, then reopen this tab.'));
        }
        const failed = job && job.state === 'error';
        return step(1, 'Google sign-in tool', failed ? 'problem' : 'todo', [
            el('div', { class: 'gs-note' }, failed ? `The download did not finish: ${(job.error && job.error.message) || 'unknown problem'}`
                : 'Google only signs people in through its own tool. The app downloads a copy for itself.',
                infoTip('The Google Cloud CLI, from dl.google.com, checked against a known checksum. It is kept in the app\u2019s own folder, with its usage reporting turned off.')),
            el('button', { type: 'button', class: 'button button-small', disabled: busy, onclick: () => act('/v1/google/signin/install') },
                icon('download', { size: 13 }), failed ? 'Try again' : `Install (${fmtBytes(t.download_bytes)})`),
        ]);
    }

    function signInStep() {
        const login = data.login;
        if (data.signed_in) {
            return step(2, 'Sign in with Google', 'done', [
                el('div', { class: 'gs-note' }, 'Signed in', data.account ? [' as ', el('strong', null, data.account)] : null, '.',
                    data.from_app ? null : ' (From the Google sign-in already on this computer.)'),
                data.from_app ? el('button', { type: 'button', class: 'button-secondary button-small', disabled: busy,
                    onclick: () => act('/v1/google/signout', { done: 'Signed out of Google.' }) }, 'Sign out') : null,
            ]);
        }
        if (login.state === 'waiting') {
            if (login.url && opened !== login.url && data.tool.source !== 'app') opened = login.url;
            return step(2, 'Sign in with Google', 'working', [
                el('div', { class: 'gs-note' }, el('span', { class: 'spinner spinner-small', 'aria-hidden': 'true' }),
                    ' Finish signing in in your browser. This page updates when you are done.'),
                el('div', { class: 'row' },
                    login.url ? el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => openExternal(login.url) },
                        icon('external', { size: 13 }), 'Open the sign-in page again') : null,
                    el('button', { type: 'button', class: 'button-secondary button-small', onclick: () => act('/v1/google/signin/cancel') }, 'Cancel')),
            ]);
        }
        return step(2, 'Sign in with Google', login.state === 'error' ? 'problem' : 'todo', [
            login.state === 'error' ? el('div', { class: 'gs-note gs-bad', role: 'alert' }, login.message || 'The sign-in did not finish.') : null,
            el('div', { class: 'gs-note' }, 'Opens Google in your browser. Use the Google account that can use the project above.'),
            el('button', { type: 'button', class: 'button button-small', disabled: busy || !data.tool.installed,
                onclick: () => act('/v1/google/signin/start') }, 'Sign in with Google'),
        ]);
    }

    function render() {
        if (!data) return;
        replace(host, el('div', { class: 'gs-box' },
            el('div', { class: 'gs-head' }, 'Sign in', data.signed_in ? badge('Signed in', 'good') : badge('Not signed in', 'neutral')),
            data.signed_in ? null : el('div', { class: 'gs-state' }, badge('Not signed in', 'neutral')),
            toolStep(), signInStep()));
    }

    on('job-finished', (job) => { if (job && job.kind === 'google_cli_install') load(); });
    load();
    return { refresh: load };
}
