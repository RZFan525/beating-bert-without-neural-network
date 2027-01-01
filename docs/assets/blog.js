(() => {
  const root = document.documentElement;
  const $ = selector => document.querySelector(selector);
  const article = $("#article");
  const toc = $(".contents ol");
  const entries = [...toc.querySelectorAll("a")];
  const heads = entries.map(a => document.getElementById(a.hash.slice(1)));
  const toggle = [...document.querySelectorAll("a[hreflang]")];
  const scores = $("#scores");
  const theme = $("#theme");
  const heading = $(".heading");
  const query = new URLSearchParams(location.search).get("lang");

  if (location.protocol === "file:") {
    for (const a of toggle) a.href += "index.html";
  }
  if (['en', 'zh'].includes(query) && root.dataset.article !== query) {
    location.replace(toggle[0].href + location.hash);
    return;
  }
  theme.hidden = false;
  const system = matchMedia("(prefers-color-scheme: dark)");
  let chosen = root.dataset.theme;
  function updateTheme() {
    root.dataset.theme = chosen || (system.matches ? "dark" : "light");
  }
  updateTheme();
  system.addEventListener("change", updateTheme);
  theme.onclick = () => {
    chosen = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("bert-theme", chosen); } catch {}
    updateTheme();
  };

  function followFragment() {
    if (location.hash === "#scores") scores.open = true;
    if (location.hash === "#zh" && root.dataset.article === "en") location.replace(toggle[0].href);
    if (location.hash === "#en" && root.dataset.article === "zh") location.replace(toggle[0].href);
  }
  followFragment();
  window.addEventListener("hashchange", followFragment);

  // Keep the active entry in view when a long outline scrolls independently.
  let queued = false;
  let last = -1;
  function reading() {
    queued = false;
    const deep = heading.getBoundingClientRect().bottom < 0;
    root.classList.toggle("reading", deep);
    const region = scores.getBoundingClientRect();
    const viewing = scores.open && region.bottom > 0 && region.top < innerHeight;
    root.classList.toggle("tables-visible", viewing);
    let at = -1;
    heads.forEach((h, i) => { if (h.getBoundingClientRect().top <= 68) at = i; });
    if (scrollY > 0 && scrollY + innerHeight >= root.scrollHeight - 2) at = heads.length - 1;
    if (at !== last) {
      entries[last]?.removeAttribute("aria-current");
      const link = entries[at];
      if (link) {
        link.setAttribute("aria-current", "location");
        if (toc.scrollHeight > toc.clientHeight) {
          const item = link.getBoundingClientRect();
          const bounds = toc.getBoundingClientRect();
          if (item.top < bounds.top || item.bottom > bounds.bottom) {
            toc.scrollTop += item.top - bounds.top - toc.clientHeight / 3;
          }
        }
      } else toc.scrollTop = 0;
      last = at;
    }
    const target = viewing && region.top <= 68 ? "scores" : (heads[at]?.id || (deep ? "article" : ""));
    for (const a of toggle) if (a.hash.slice(1) !== target) a.hash = target;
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
  const finder = $("#finder");
  if (!viewer.showModal || !finder.showModal) return;
  const photo = viewer.querySelector("img");
  for (const image of article.querySelectorAll("img")) {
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

  const find = $("#find");
  const input = $("#finder input");
  const matches = $(".matches");
  const items = [];
  let title = $("h1").textContent;
  for (const node of article.querySelectorAll(":scope > :is(h2,h3,p,blockquote), :scope > ol > li, :scope > ul > li")) {
    const isHeading = /^H[23]$/.test(node.tagName);
    const text = node.textContent.trim().replace(/#$/, "");
    if (isHeading) title = text;
    if (text) items.push({node, title, text, isHeading});
  }
  function results() {
    matches.replaceChildren();
    const word = input.value.toLowerCase().trim();
    let count = 0;
    items.forEach(({node, title, text, isHeading}, index) => {
      if (count >= 40 || (!word && !isHeading)) return;
      const i = text.toLowerCase().indexOf(word);
      if (i < 0) return;
      node.id ||= "line-" + index;
      const link = document.createElement("a");
      link.href = "#" + node.id;
      const heading = document.createElement("b");
      heading.textContent = title;
      link.append(heading);
      if (!isHeading) {
        const start = Math.max(0,i-34), end = i+word.length+80;
        link.append((start ? "…" : "") + text.slice(start,end) + (end < text.length ? "…" : ""));
      }
      link.onclick = () => finder.close();
      matches.append(link);
      count++;
    });
    if (!count) {
      const p = document.createElement("p");
      p.textContent = matches.dataset.none;
      matches.append(p);
    }
    matches.scrollTop = 0;
  }
  find.hidden = false;
  find.onclick = () => { input.value = ""; results(); finder.showModal(); input.focus(); };
  finder.onclick = e => { if (e.target === finder) finder.close(); };
  input.oninput = results;
  input.onkeydown = e => {
    if (e.key === "Enter") {
      e.preventDefault();
      matches.querySelector("a")?.click();
    }
  };
  document.addEventListener("keydown", e => {
    if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !$("dialog[open]")) {
      e.preventDefault();
      find.click();
    }
  });
})();
