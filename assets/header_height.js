// Keeps the CSS variable --header-h equal to the sticky header's height, so the first screen
// (numbers + heatmap + the three rule cards) fills exactly the rest of the window.
(function () {
  function watch() {
    var header = document.getElementById("header");
    if (!header) { return setTimeout(watch, 200); }
    var set = function () {
      document.documentElement.style.setProperty("--header-h", header.offsetHeight + "px");
    };
    new ResizeObserver(set).observe(header);
    set();
  }
  watch();
})();
