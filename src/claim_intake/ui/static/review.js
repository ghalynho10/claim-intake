/* The review pages' small enhancement layer (spec 0007, AC-8).

   Everything here sits on top of pages that already work with no JavaScript.
   Every listener is on `document`, so it survives an htmx boosted swap of the
   body. The contract with the templates:
     [data-cites] / [data-note]  on a field row: its cited line ids, and the
                                 note copied into #pane-note
     #pane-note                  the polite live region under the email title
     [data-model]                on a field input: what the model read
     <input id>-changed          the "Changed by you" note, hidden when equal
     .review-form[data-busy]     "approve" or "reject" while a request runs
*/
(function () {
  "use strict";

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  function clearHighlight() {
    document.querySelectorAll(".line.is-cited").forEach(function (line) {
      line.classList.remove("is-cited");
    });
    document.querySelectorAll(".row.is-active").forEach(function (row) {
      row.classList.remove("is-active");
    });
  }

  // Scroll only the email pane, never the page, so focus stays in view.
  function showLine(line) {
    var pane = line.closest(".email");
    if (!pane) {
      return;
    }
    var top = line.offsetTop - pane.clientHeight / 3;
    pane.scrollTo({ top: Math.max(top, 0), behavior: reduceMotion.matches ? "auto" : "smooth" });
  }

  // (1) A field gets focus: highlight its cited lines and say which they are.
  document.addEventListener("focusin", function (event) {
    var target = event.target;
    if (!(target instanceof Element) || !target.matches("input, select")) {
      return;
    }
    var row = target.closest("[data-cites]");
    if (!row) {
      return;
    }
    clearHighlight();
    row.classList.add("is-active");
    var ids = (row.getAttribute("data-cites") || "").split(" ").filter(Boolean);
    var first = null;
    ids.forEach(function (id) {
      var line = document.getElementById(id);
      if (line) {
        line.classList.add("is-cited");
        first = first || line;
      }
    });
    if (first) {
      showLine(first);
    }
    var note = document.getElementById("pane-note");
    if (note) {
      note.textContent = row.getAttribute("data-note") || "";
    }
  });

  // A same page link (a line chip, "Next field to check", an error summary
  // link) lights its own target through `:target`, so the field lit by focus
  // goes dark and its note is emptied: only the last thing used is lit.
  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element) || !target.closest('.review-form a[href^="#"]')) {
      return;
    }
    clearHighlight();
    var note = document.getElementById("pane-note");
    if (note) {
      note.textContent = "";
    }
  });

  // (2) "Changed by you" follows the typed value, and so does aria-describedby.
  function markChanged(event) {
    var input = event.target;
    if (!(input instanceof Element) || !input.hasAttribute("data-model")) {
      return;
    }
    var marker = document.getElementById(input.id + "-changed");
    if (!marker) {
      return;
    }
    var changed = input.value.trim() !== (input.getAttribute("data-model") || "").trim();
    marker.hidden = !changed;
    var ids = (input.getAttribute("aria-describedby") || "").split(" ").filter(Boolean);
    ids = ids.filter(function (id) {
      return id !== marker.id;
    });
    if (changed) {
      // The server's order: error, changed, check, evidence (always last).
      // So "changed" goes right after the error, or first when there is none.
      ids.splice(ids[0] === input.id + "-error" ? 1 : 0, 0, marker.id);
    }
    input.setAttribute("aria-describedby", ids.join(" "));
  }
  document.addEventListener("input", markChanged);
  document.addEventListener("change", markChanged);

  // (3) Mark which button sent the review form, so CSS shows its busy words.
  // Capture phase: htmx sends the request from its own listener on the form,
  // so the mark must be set before the event reaches the form.
  document.addEventListener("submit", function (event) {
    var form = event.target;
    var button = event.submitter;
    if (!(form instanceof HTMLFormElement) || !form.classList.contains("review-form")) {
      return;
    }
    if (button && button.classList.contains("action")) {
      form.setAttribute("data-busy", button.value);
    }
  }, true);

  function clearBusy() {
    document.querySelectorAll(".review-form[data-busy]").forEach(function (form) {
      form.removeAttribute("data-busy");
    });
  }
  // A request that swaps nothing (a network error) leaves the form in place.
  document.addEventListener("htmx:afterRequest", clearBusy);
  // Back to a page kept in the browser's cache after a plain submit.
  window.addEventListener("pageshow", clearBusy);
})();
