(() => {
  const root = document.documentElement;
  const $ = selector => document.querySelector(selector);
  const outline = $(".contents details");
  const toc = $(".contents ol");
  const entries = [...toc.querySelectorAll("a")];
  const heads = entries.map(a => document.getElementById(a.hash.slice(1)));
  const language = $(".languages a");
  const scores = $("#scores");
  const theme = $("#theme");
  const toolbar = $(".toolbar");
  const progress = $(".progress");
  const compact = matchMedia("(max-width: 940px)");
  const query = new URLSearchParams(location.search).get("lang");

  if (location.protocol === "file:") language.href += "index.html";
  const other = root.dataset.article === "en" ? "zh" : "en";
  if (query === other || location.hash === "#" + other) {
    location.replace(language.href + (query === other ? location.hash : ""));
    return;
  }
  theme.hidden = false;
  const system = matchMedia("(prefers-color-scheme: dark)");
  let manual = false;
  try { manual = !!localStorage.getItem("bert-theme"); } catch {}
  function switchTheme(dark) {
    root.dataset.theme = dark ? "dark" : "light";
    theme.setAttribute("aria-pressed", String(dark));
  }
  switchTheme(manual ? root.dataset.theme === "dark" : system.matches);
  system.addEventListener("change", () => { if (!manual) switchTheme(system.matches); });
  theme.onclick = () => {
    manual = true;
    switchTheme(root.dataset.theme !== "dark");
    try { localStorage.setItem("bert-theme", root.dataset.theme); } catch {}
  };

  outline.open = !compact.matches;
  compact.addEventListener("change", () => { outline.open = !compact.matches; });
  toc.addEventListener("click", event => {
    if (compact.matches && event.target.closest("a")) outline.open = false;
  });

  function followFragment() {
    if (location.hash === "#scores") scores.open = true;
  }
  followFragment();
  window.addEventListener("hashchange", followFragment);

  let queued = false;
  let last = -1;
  function reading() {
    queued = false;
    const top = toolbar.offsetHeight;
    const total = Math.max(1, root.scrollHeight - innerHeight);
    const fraction = Math.min(1, Math.max(0, scrollY / total));
    progress.style.transform = "scaleX(" + fraction + ")";
    const region = scores.getBoundingClientRect();
    const viewing = scores.open && region.bottom > top && region.top < innerHeight;
    root.classList.toggle("tables-visible", viewing);
    let at = -1;
    heads.forEach((h, i) => { if (h.getBoundingClientRect().top <= top + 56) at = i; });
    if (fraction > .999) at = heads.length - 1;
    if (at !== last) {
      entries[last]?.removeAttribute("aria-current");
      const link = entries[at];
      if (link) {
        link.setAttribute("aria-current", "location");
        if (!compact.matches && toc.scrollHeight > toc.clientHeight) {
          const item = link.getBoundingClientRect();
          const bounds = toc.getBoundingClientRect();
          if (item.top < bounds.top || item.bottom > bounds.bottom) {
            toc.scrollTop += item.top - bounds.top - toc.clientHeight / 3;
          }
        }
      } else toc.scrollTop = 0;
      last = at;
    }
    // Use matching section IDs for the two translations, including the expanded scores.
    const belowIntro = $("#article").getBoundingClientRect().top < top;
    const target = viewing && region.top <= top + 56 ? "scores" : (heads[at]?.id || (belowIntro ? "article" : ""));
    if (language.hash.slice(1) !== target) language.hash = target;
  }
  function schedule() {
    if (!queued) requestAnimationFrame(reading);
    queued = true;
  }
  reading();
  window.addEventListener("scroll", schedule, {passive:true});
  window.addEventListener("resize", schedule);
  window.addEventListener("load", schedule);
  scores.addEventListener("toggle", schedule);
  outline.addEventListener("toggle", schedule);

  const copy = $("#copy");
  const citation = $(".language-bibtex");
  const initial = copy.textContent;
  let timer;
  copy.hidden = false;
  copy.setAttribute("aria-live","polite");
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copy.textContent = copy.dataset.copied;
    } catch {
      const selected = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(citation);
      selected.removeAllRanges();
      selected.addRange(range);
      copy.textContent = root.lang === "en" ? "Selected" : "已选中";
    }
    clearTimeout(timer);
    timer = setTimeout(() => { copy.textContent = initial; }, 1800);
  };

  const viewer = $("#viewer");
  if (!viewer.showModal) return;
  const photo = viewer.querySelector("img");
  for (const image of document.querySelectorAll("main img")) {
    image.tabIndex = 0;
    image.setAttribute("role", "button");
    image.setAttribute("aria-haspopup", "dialog");
    image.onclick = () => {
      photo.src = image.src;
      photo.alt = image.alt;
      viewer.showModal();
    };
    image.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        image.click();
      }
    };
  }
  viewer.onclick = () => viewer.close();
})();
