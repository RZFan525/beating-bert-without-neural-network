(() => {
  const root = document.documentElement;
  const theme = document.querySelector("#theme");
  const toc = document.querySelector(".toc");
  const narrow = matchMedia("(max-width: 1000px)");
  const scores = document.querySelector("#scores");
  const header = document.querySelector(".bar");
  const progress = document.querySelector("#progress");
  const alternate = document.querySelector(".languages a:not([aria-current])");
  const links = [...toc.querySelectorAll("nav a")];
  const sections = links.map(a => document.querySelector(a.hash));

  theme.hidden = false;
  theme.onclick = () => {
    const dark = getComputedStyle(root).colorScheme === "dark";
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("bert-theme", root.dataset.theme); } catch {}
  };
  toc.open = !narrow.matches;
  narrow.addEventListener("change", () => { toc.open = !narrow.matches; });
  toc.addEventListener("click", event => {
    if (narrow.matches && event.target.closest("a")) toc.open = false;
  });

  // Keep a direct link to the results usable, including after switching languages.
  function restoreTable() {
    if (location.hash !== "#scores") return;
    scores.open = true;
    requestAnimationFrame(() => scores.scrollIntoView());
  }
  restoreTable();
  window.addEventListener("hashchange", restoreTable);
  if (location.protocol === "file:") {
    for (const link of document.querySelectorAll(".languages a")) link.href += "index.html";
  }

  let scheduled = false;
  function syncReadingPosition() {
    scheduled = false;
    const height = header.offsetHeight + 58;
    const total = Math.max(1, root.scrollHeight - innerHeight);
    const ratio = Math.min(1, Math.max(0, scrollY / total));
    progress.style.transform = "scaleX(" + ratio + ")";
    let current = -1;
    sections.forEach((s, i) => {
      if (s.getBoundingClientRect().top <= height) current = i;
    });
    if (ratio > .999) current = sections.length - 1;
    links.forEach((a, i) => {
      if (i === current) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
    const table = scores.getBoundingClientRect();
    const inTable = scores.open && table.top < height && table.bottom > height;
    toc.parentElement.classList.toggle("outside-tables",
      !scores.open || table.top > innerHeight || table.bottom < header.offsetHeight);
    const target = inTable ? "scores" : sections[current]?.id;
    alternate.hash = target || "";
  }
  function update() {
    if (!scheduled) requestAnimationFrame(syncReadingPosition);
    scheduled = true;
  }
  window.addEventListener("scroll", update, {passive: true});
  window.addEventListener("resize", update);
  window.addEventListener("load", update);
  scores.addEventListener("toggle", update);
  syncReadingPosition();

  const copy = document.querySelector("#copy");
  const citation = document.querySelector(".language-bibtex");
  const original = copy.textContent;
  let reset;
  copy.hidden = false;
  copy.setAttribute("aria-live", "polite");
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copy.textContent = copy.dataset.copied;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = root.lang === "en" ? "Selected" : "已选中";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { copy.textContent = original; }, 2200);
  };
})();
