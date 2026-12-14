// Hints: the small text bubbles of every element with a `data-tip` attribute.
//
// One bubble for the whole app, attached to <body> and positioned in the
// window, so it is never cut off or covered by a card, a scrolling list, or a
// sticky bar the way a bubble drawn inside the element can be. It opens above
// the element (below when there is no room, and for the header), follows
// `data-tip-align` (start | end), and always stays inside the window.

const SHOW_DELAY_MS = 200;
const GAP = 7;       // between the element and the bubble
const MARGIN = 8;    // between the bubble and the window edge

let bubble = null;
let current = null;
let timer = null;

function ensureBubble() {
    if (!bubble) {
        bubble = document.createElement('div');
        bubble.className = 'tip-pop';
        bubble.setAttribute('role', 'tooltip');
        bubble.hidden = true;
        document.body.appendChild(bubble);
    }
    return bubble;
}

function tipTarget(node) {
    const target = node instanceof Element ? node.closest('[data-tip]') : null;
    if (!target || !target.getAttribute('data-tip')) return null;
    // An open menu or popover button explains itself; its hint would cover the menu.
    if (target.getAttribute('aria-expanded') === 'true') return null;
    return target;
}

function place(target) {
    const pop = ensureBubble();
    pop.textContent = target.getAttribute('data-tip');
    pop.hidden = false;
    pop.style.left = '0px';
    pop.style.top = '0px';
    const box = target.getBoundingClientRect();
    const size = pop.getBoundingClientRect();
    const viewW = document.documentElement.clientWidth;
    const viewH = document.documentElement.clientHeight;
    const align = target.getAttribute('data-tip-align') || (target.classList.contains('nav-tip-wrap') ? 'end' : null);

    let left;
    if (align === 'start') left = box.left;
    else if (align === 'end') left = box.right - size.width;
    else left = box.left + box.width / 2 - size.width / 2;
    left = Math.max(MARGIN, Math.min(left, viewW - size.width - MARGIN));

    const above = box.top - GAP - size.height;
    const below = box.bottom + GAP;
    const preferBelow = target.classList.contains('nav-tip-wrap');
    let top;
    if (preferBelow) top = below + size.height + MARGIN <= viewH ? below : above;
    else top = above >= MARGIN ? above : below;
    top = Math.max(MARGIN, Math.min(top, viewH - size.height - MARGIN));

    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
    pop.classList.add('is-shown');
}

function hide() {
    clearTimeout(timer);
    timer = null;
    current = null;
    if (bubble) {
        bubble.classList.remove('is-shown');
        bubble.hidden = true;
    }
}

function show(target, delay) {
    if (target === current) return;
    hide();
    current = target;
    timer = setTimeout(() => {
        timer = null;
        // The element may have been removed or changed by a re-render while waiting.
        if (current === target && target.isConnected && tipTarget(target) === target) place(target);
        else hide();
    }, delay);
}

export function initTips() {
    if (document.documentElement.classList.contains('js-tips')) return;
    document.documentElement.classList.add('js-tips');   // turns the CSS-drawn bubbles off (vvl.css)

    document.addEventListener('mouseover', (ev) => {
        const target = tipTarget(ev.target);
        if (target) show(target, SHOW_DELAY_MS);
        else if (current) hide();
    });
    document.addEventListener('mouseout', (ev) => {
        if (!current) return;
        const to = ev.relatedTarget;
        if (!(to instanceof Node) || !current.contains(to)) hide();
    });
    document.addEventListener('focusin', (ev) => {
        const target = tipTarget(ev.target);
        // Keyboard focus only: a mouse click on a button should not leave its hint up.
        if (target && ev.target instanceof Element && ev.target.matches(':focus-visible')) show(target, 0);
    });
    document.addEventListener('focusout', hide);
    document.addEventListener('mousedown', hide, true);
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') hide(); }, true);
    document.addEventListener('scroll', hide, true);
    window.addEventListener('resize', hide);
    window.addEventListener('blur', hide);
}
