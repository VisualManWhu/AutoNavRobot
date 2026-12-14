// Shared review annotations for objects.html and photos.html, kept in localStorage (one set per scene + method).
// Adapted from the iPhone check pages (iphone_captures/results/web/annot.js).
// Shape: { scene, objects: { "<id>": { verdict: "ok" | "wrong", correct: "<label>", t } },
//          misses: [ { frame, photo, x, y, name, t } ] }   (x, y: 0..1 of the photo)
(function () {
  var METHOD = new URLSearchParams(location.search).get("method") || "o3";
  var SCENE = "scene___SCENE__";
  var KEY = "r3d_annotations_" + SCENE + "_" + METHOD;
  function load() {
    try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch (e) { return null; }
  }
  var A = load() || { scene: SCENE, method: METHOD, objects: {}, misses: [] };
  function save() { localStorage.setItem(KEY, JSON.stringify(A)); }
  window.R3DAnnot = {
    data: function () { return A; },
    setVerdict: function (id, verdict, correct) {
      A.objects[String(id)] = { verdict: verdict, correct: correct || "", t: new Date().toISOString() };
      save();
    },
    clearVerdict: function (id) { delete A.objects[String(id)]; save(); },
    addMiss: function (m) { m.t = new Date().toISOString(); A.misses.push(m); save(); },
    removeMiss: function (k) { A.misses.splice(k, 1); save(); },
    exportJson: function () {
      var blob = new Blob([JSON.stringify(A, null, 1)], { type: "application/json" });
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "annotations_" + SCENE + "_" + METHOD + ".json";
      a.click();
    },
    importJson: function (onDone) {
      var inp = document.createElement("input");
      inp.type = "file"; inp.accept = "application/json,.json";
      inp.onchange = function () {
        var f = inp.files[0];
        if (!f) return;
        f.text().then(function (t) {
          var d = JSON.parse(t);
          A = { scene: d.scene || SCENE, method: d.method || METHOD, objects: d.objects || {}, misses: d.misses || [] };
          save();
          if (onDone) onDone();
        });
      };
      inp.click();
    },
    summary: function () {
      var ok = 0, wrong = 0, frag = 0;
      for (var k in A.objects) { var v = A.objects[k].verdict; if (v === "ok") ok++; else if (v === "fragment") frag++; else wrong++; }
      return "已标注：对 " + ok + "，碎片 " + frag + "，错 " + wrong + "，漏检 " + A.misses.length;
    }
  };
})();
