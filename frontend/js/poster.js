/* Self-contained ISO/IEC 18004 Byte-mode QR Code & Bilingual Missing Person Poster Generator */

const QR_VERSIONS_M = [
  null,
  { ver: 1, size: 21, dataBytes: 16, ecPerBlock: 10, blocks: [1], align: [] },
  { ver: 2, size: 25, dataBytes: 28, ecPerBlock: 16, blocks: [1], align: [6, 18] },
  { ver: 3, size: 29, dataBytes: 44, ecPerBlock: 26, blocks: [1], align: [6, 22] },
  { ver: 4, size: 33, dataBytes: 64, ecPerBlock: 18, blocks: [2], align: [6, 26] },
  { ver: 5, size: 37, dataBytes: 86, ecPerBlock: 24, blocks: [2], align: [6, 30] },
  { ver: 6, size: 41, dataBytes: 108, ecPerBlock: 16, blocks: [4], align: [6, 34] },
  { ver: 7, size: 45, dataBytes: 124, ecPerBlock: 18, blocks: [4, 1], align: [6, 22, 38] },
  { ver: 8, size: 49, dataBytes: 154, ecPerBlock: 22, blocks: [2, 2], align: [6, 24, 42] },
];

// Compact Version specs (Level M: total codewords split into exact RS blocks for versions 1-8)
const QR_SPEC_M = {
  1: { size: 21, blocks: [[16, 10]], align: [] },
  2: { size: 25, blocks: [[28, 16]], align: [6, 18] },
  3: { size: 29, blocks: [[44, 26]], align: [6, 22] },
  4: { size: 33, blocks: [[32, 18], [32, 18]], align: [6, 26] },
  5: { size: 37, blocks: [[43, 24], [43, 24]], align: [6, 30] },
  6: { size: 41, blocks: [[27, 16], [27, 16], [27, 16], [27, 16]], align: [6, 34] },
  7: { size: 45, blocks: [[31, 18], [31, 18], [31, 18], [31, 18]], align: [6, 22, 38] },
  8: { size: 49, blocks: [[38, 22], [38, 22], [39, 22], [39, 22]], align: [6, 24, 42] },
};

const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
})();

function gfMul(a, b) {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGeneratorPoly(deg) {
  let poly = [1];
  for (let i = 0; i < deg; i++) {
    const next = new Array(poly.length + 1).fill(0);
    const factor = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], factor);
    }
    poly = next;
  }
  return poly;
}

function rsEncode(data, ecLen) {
  const gen = rsGeneratorPoly(ecLen);
  const res = new Uint8Array(data.length + ecLen);
  res.set(data, 0);
  for (let i = 0; i < data.length; i++) {
    const coef = res[i];
    if (coef !== 0) {
      for (let j = 0; j < gen.length; j++) res[i + j] ^= gfMul(gen[j], coef);
    }
  }
  return Array.from(res.slice(data.length));
}

function makeQrMatrix(text) {
  const bytes = Array.from(new TextEncoder().encode(String(text || "")));
  let ver = 1;
  while (ver <= 8) {
    const cap = QR_SPEC_M[ver].blocks.reduce((s, b) => s + b[0], 0);
    if (bytes.length + 2 <= cap) break;
    ver++;
  }
  if (ver > 8) throw new Error("QR text too long");

  const spec = QR_SPEC_M[ver];
  const n = spec.size;
  const totalData = spec.blocks.reduce((s, b) => s + b[0], 0);

  // Build bitstream: Byte mode (0100), 8-bit length, payload, terminator + padding
  const bits = [];
  const pushBits = (val, len) => {
    for (let i = len - 1; i >= 0; i--) bits.push((val >> i) & 1);
  };
  pushBits(0b0100, 4);
  pushBits(bytes.length, 8);
  for (const b of bytes) pushBits(b, 8);
  const rem = totalData * 8 - bits.length;
  for (let i = 0; i < Math.min(4, rem); i++) bits.push(0);
  while (bits.length % 8 !== 0) bits.push(0);
  const padBytes = [0xec, 0x11];
  let pi = 0;
  while (bits.length < totalData * 8) {
    pushBits(padBytes[pi % 2], 8);
    pi++;
  }

  const rawData = [];
  for (let i = 0; i < bits.length; i += 8) {
    let v = 0;
    for (let j = 0; j < 8; j++) v = (v << 1) | bits[i + j];
    rawData.push(v);
  }

  // Split into RS blocks & interleave
  let offset = 0;
  const dBlocks = [];
  const eBlocks = [];
  for (const [dLen, eLen] of spec.blocks) {
    const slice = rawData.slice(offset, offset + dLen);
    offset += dLen;
    dBlocks.push(slice);
    eBlocks.push(rsEncode(slice, eLen));
  }
  const finalBytes = [];
  const maxD = Math.max(...dBlocks.map(b => b.length));
  for (let i = 0; i < maxD; i++) for (const b of dBlocks) if (i < b.length) finalBytes.push(b[i]);
  const maxE = Math.max(...eBlocks.map(b => b.length));
  for (let i = 0; i < maxE; i++) for (const b of eBlocks) if (i < b.length) finalBytes.push(b[i]);

  const codeBits = [];
  for (const b of finalBytes) for (let i = 7; i >= 0; i--) codeBits.push((b >> i) & 1);

  const grid = Array.from({ length: n }, () => new Int8Array(n).fill(-1));
  const fixed = Array.from({ length: n }, () => new Uint8Array(n));

  const setFixed = (r, c, val) => {
    if (r >= 0 && r < n && c >= 0 && c < n) {
      grid[r][c] = val ? 1 : 0;
      fixed[r][c] = 1;
    }
  };

  const drawFinder = (r0, c0) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const r = r0 + dr, c = c0 + dc;
        if (r < 0 || r >= n || c < 0 || c >= n) continue;
        const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const onBorder = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const inInner = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        setFixed(r, c, inOuter && (onBorder || inInner));
      }
    }
  };
  drawFinder(0, 0);
  drawFinder(0, n - 7);
  drawFinder(n - 7, 0);

  // Alignment patterns
  const alignCoords = spec.align;
  for (const ar of alignCoords) {
    for (const ac of alignCoords) {
      if (fixed[ar][ac]) continue;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const val = Math.abs(dr) === 2 || Math.abs(dc) === 2 || (dr === 0 && dc === 0);
          setFixed(ar + dr, ac + dc, val);
        }
      }
    }
  }

  // Timing patterns & dark module
  for (let i = 8; i < n - 8; i++) {
    if (!fixed[6][i]) setFixed(6, i, i % 2 === 0);
    if (!fixed[i][6]) setFixed(i, 6, i % 2 === 0);
  }
  setFixed(n - 8, 8, 1);

  // Reserve version info (>= 7) & format info slots
  for (let i = 0; i < 9; i++) {
    if (!fixed[8][i]) setFixed(8, i, 0);
    if (!fixed[i][8]) setFixed(i, 8, 0);
  }
  for (let i = 0; i < 8; i++) {
    if (!fixed[8][n - 1 - i]) setFixed(8, n - 1 - i, 0);
    if (!fixed[n - 1 - i][8]) setFixed(n - 1 - i, 8, 0);
  }
  if (ver >= 7) {
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 3; j++) {
        setFixed(n - 11 + j, i, 0);
        setFixed(i, n - 11 + j, 0);
      }
    }
  }

  // Place data bits zig-zag
  let bitIdx = 0;
  let up = true;
  for (let col = n - 1; col >= 1; col -= 2) {
    if (col === 6) col = 5;
    for (let step = 0; step < n; step++) {
      const r = up ? n - 1 - step : step;
      for (const c of [col, col - 1]) {
        if (!fixed[r][c]) {
          grid[r][c] = bitIdx < codeBits.length ? codeBits[bitIdx++] : 0;
        }
      }
    }
    up = !up;
  }

  // Compute version info bits if ver >= 7
  let verBits = 0;
  if (ver >= 7) {
    let remV = ver << 12;
    for (let i = 17; i >= 12; i--) if ((remV >> i) & 1) remV ^= 0x1f25 << (i - 12);
    verBits = (ver << 12) | remV;
  }

  const writeFormatAndVersion = (mat, maskId) => {
    // ECC Level M = 00 -> 5-bit value = maskId
    let fmt = maskId << 10;
    for (let i = 14; i >= 10; i--) if ((fmt >> i) & 1) fmt ^= 0x537 << (i - 10);
    const fmtBits = ((maskId << 10) | fmt) ^ 0x5412;

    for (let i = 0; i <= 5; i++) mat[8][i] = (fmtBits >> (14 - i)) & 1;
    mat[8][7] = (fmtBits >> 8) & 1;
    mat[8][8] = (fmtBits >> 7) & 1;
    mat[7][8] = (fmtBits >> 6) & 1;
    for (let i = 0; i <= 5; i++) mat[5 - i][8] = (fmtBits >> (5 - i)) & 1;

    for (let i = 0; i <= 6; i++) mat[n - 1 - i][8] = (fmtBits >> (14 - i)) & 1;
    for (let i = 0; i <= 7; i++) mat[8][n - 8 + i] = (fmtBits >> (7 - i)) & 1;

    if (ver >= 7) {
      for (let i = 0; i < 18; i++) {
        const b = (verBits >> i) & 1;
        const a = Math.floor(i / 3), c = i % 3;
        mat[a][n - 11 + c] = b;
        mat[n - 11 + c][a] = b;
      }
    }
  };

  const maskFn = (id, r, c) => {
    switch (id) {
      case 0: return (r + c) % 2 === 0;
      case 1: return r % 2 === 0;
      case 2: return c % 3 === 0;
      case 3: return (r + c) % 3 === 0;
      case 4: return (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0;
      case 5: return ((r * c) % 2) + ((r * c) % 3) === 0;
      case 6: return (((r * c) % 2) + ((r * c) % 3)) % 2 === 0;
      default: return (((r + c) % 2) + ((r * c) % 3)) % 2 === 0;
    }
  };

  const penalty = mat => {
    let score = 0;
    // Rule 1: runs >= 5
    for (let r = 0; r < n; r++) {
      let run = 1;
      for (let c = 1; c < n; c++) {
        if (mat[r][c] === mat[r][c - 1]) run++;
        else { if (run >= 5) score += 3 + (run - 5); run = 1; }
      }
      if (run >= 5) score += 3 + (run - 5);
    }
    for (let c = 0; c < n; c++) {
      let run = 1;
      for (let r = 1; r < n; r++) {
        if (mat[r][c] === mat[r - 1][c]) run++;
        else { if (run >= 5) score += 3 + (run - 5); run = 1; }
      }
      if (run >= 5) score += 3 + (run - 5);
    }
    // Rule 2: 2x2 blocks
    for (let r = 0; r < n - 1; r++) {
      for (let c = 0; c < n - 1; c++) {
        const v = mat[r][c];
        if (v === mat[r][c + 1] && v === mat[r + 1][c] && v === mat[r + 1][c + 1]) score += 3;
      }
    }
    return score;
  };

  let bestMat = null;
  let bestScore = Infinity;
  for (let maskId = 0; maskId < 8; maskId++) {
    const candidate = grid.map((row, r) => row.map((v, c) => (fixed[r][c] ? v : (maskFn(maskId, r, c) ? v ^ 1 : v))));
    writeFormatAndVersion(candidate, maskId);
    const s = penalty(candidate);
    if (s < bestScore) { bestScore = s; bestMat = candidate; }
  }
  return bestMat.map(row => Array.from(row));
}

function drawQrToCanvas(ctx, text, x, y, size) {
  const mat = makeQrMatrix(text);
  const n = mat.length;
  const pad = 3;
  const mod = size / (n + pad * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x, y, size, size);
  ctx.fillStyle = "#0f172a";
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (mat[r][c]) {
        ctx.fillRect(
          Math.floor(x + (c + pad) * mod),
          Math.floor(y + (r + pad) * mod),
          Math.ceil(mod),
          Math.ceil(mod)
        );
      }
    }
  }
}

function wrapCanvasText(ctx, text, x, y, maxW, lineH) {
  const words = String(text || "-").split(/\s+/);
  let line = "";
  let cy = y;
  for (const w of words) {
    const test = line ? `${line} ${w}` : w;
    if (ctx.measureText(test).width > maxW && line) {
      ctx.fillText(line, x, cy);
      line = w;
      cy += lineH;
    } else {
      line = test;
    }
  }
  if (line) {
    ctx.fillText(line, x, cy);
    cy += lineH;
  }
  return cy;
}

function loadImageAsync(src) {
  return new Promise((resolve) => {
    if (!src) return resolve(null);
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = src;
  });
}

async function renderMissingPoster(canvas, caseData, posterLang = "en") {
  const W = 1080, H = 1440;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  const isHi = posterLang === "hi";
  const L = isHi ? {
    alert: "लापता व्यक्ति की तलाश",
    sub: "MISSING PERSON ALERT · कृपया पहचानने में मदद करें",
    caseId: "केस आईडी:",
    age: "उम्र:",
    gender: "लिंग:",
    missingSince: "लापता होने की तिथि:",
    lastSeen: "अंतिम बार देखे जाने का स्थान:",
    marks: "पहचान चिह्न / कपड़े:",
    seenHeading: "क्या आपने इस व्यक्ति को देखा है?",
    sketchBadge: "फॉरेंसिक / गवाह स्केच",
    sketchSub: "चेहरे का स्केच (फोटो उपलब्ध नहीं) · कृपया पहचानने में मदद करें",
    scanPrompt: "तुरंत जानकारी / फोटो भेजने के लिए QR कोड स्कैन करें या आपातकालीन हेल्पलाइन पर कॉल करें:",
    helpline: "आपातकालीन हेल्पलाइन: 112",
    footer: "MPIS · कोड फॉर कॉज़ · सुरक्षित एवं सत्यापित पहचान प्रणाली",
  } : {
    alert: "MISSING PERSON",
    sub: "लापता व्यक्ति की सूचना · PLEASE HELP LOCATE",
    caseId: "CASE ID:",
    age: "Age:",
    gender: "Gender:",
    missingSince: "Missing Since:",
    lastSeen: "Last Seen Location:",
    marks: "Identifying Marks / Clothing:",
    seenHeading: "HAVE YOU SEEN THIS PERSON?",
    sketchBadge: "WITNESS / FORENSIC SKETCH",
    sketchSub: "Artist / Witness Sketch · Please help identify this person",
    scanPrompt: "Scan the QR code to report a sighting & upload a photo immediately, or call helpline:",
    helpline: "Emergency Helpline: 112",
    footer: "MPIS · Code4Cause · Missing Person Identification System",
  };

  // Background
  ctx.fillStyle = "#f7f4ee";
  ctx.fillRect(0, 0, W, H);

  // Top Alert Banner
  ctx.fillStyle = "#b91c1c";
  ctx.fillRect(0, 0, W, 195);
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 68px Inter, Arial, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(L.alert, W / 2, 102);
  ctx.font = "600 24px Inter, Arial, sans-serif";
  ctx.fillStyle = "#fee2e2";
  ctx.fillText(L.sub, W / 2, 154);

  // Case ID Pill
  ctx.fillStyle = "#143a69";
  ctx.fillRect(0, 195, W, 62);
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 28px Inter, Arial, sans-serif";
  ctx.fillText(`${L.caseId} ${caseData.code || caseData.case_id || "-"}`, W / 2, 236);

  // Photo Box
  const photoY = 290, photoSize = 480;
  const photoX = (W - photoSize) / 2;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(photoX - 12, photoY - 12, photoSize + 24, photoSize + 24);
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 3;
  ctx.strokeRect(photoX - 12, photoY - 12, photoSize + 24, photoSize + 24);

  let photoImg = await loadImageAsync(caseData.photoSrc);
  if (!photoImg && caseData.fallbackPhotoUrl) {
    photoImg = await loadImageAsync(caseData.fallbackPhotoUrl);
  }
  if (photoImg) {
    const ratio = Math.min(photoSize / photoImg.width, photoSize / photoImg.height);
    const dw = photoImg.width * ratio;
    const dh = photoImg.height * ratio;
    ctx.drawImage(photoImg, photoX + (photoSize - dw) / 2, photoY + (photoSize - dh) / 2, dw, dh);
  } else {
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(photoX, photoY, photoSize, photoSize);
    ctx.fillStyle = "#64748b";
    ctx.font = "bold 26px Inter, sans-serif";
    ctx.fillText("Photo Unavailable", W / 2, photoY + photoSize / 2);
  }

  if (caseData.is_sketch) {
    // High-contrast badge on the sketch frame so the public knows this is a sketch image
    ctx.fillStyle = "rgba(21, 35, 59, 0.88)";
    ctx.fillRect(photoX, photoY + photoSize - 44, photoSize, 44);
    ctx.fillStyle = "#fde68a";
    ctx.font = "bold 21px Inter, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(L.sketchBadge, W / 2, photoY + photoSize - 15);
  }

  // Name Title
  ctx.fillStyle = "#15233b";
  ctx.font = "bold 52px Fraunces, Georgia, serif";
  ctx.fillText(caseData.name || "Unknown", W / 2, 845);

  // Details Card
  const cardX = 64, cardY = 875, cardW = W - 128, cardH = 260;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(cardX, cardY, cardW, cardH);
  ctx.strokeStyle = "#e4dfd3";
  ctx.lineWidth = 2;
  ctx.strokeRect(cardX, cardY, cardW, cardH);

  ctx.textAlign = "left";
  let dy = cardY + 46;
  const lx = cardX + 32;
  ctx.font = "bold 26px Inter, Arial, sans-serif";
  ctx.fillStyle = "#15233b";
  ctx.fillText(`${L.age} ${caseData.age ?? "-"}    |    ${L.gender} ${caseData.gender || "-"}`, lx, dy);
  dy += 42;
  ctx.fillText(`${L.missingSince} ${caseData.date_missing || "-"}`, lx, dy);
  dy += 44;
  ctx.fillStyle = "#1d4e89";
  dy = wrapCanvasText(ctx, `${L.lastSeen} ${caseData.last_seen_location || "-"}`, lx, dy, cardW - 64, 34);
  dy += 6;
  ctx.fillStyle = "#475569";
  ctx.font = "500 24px Inter, Arial, sans-serif";
  wrapCanvasText(ctx, `${L.marks} ${caseData.marks || "-"}`, lx, dy, cardW - 64, 32);

  // Bottom QR & Call to Action Footer Box
  const qrBoxY = 1165, qrBoxH = 220;
  ctx.fillStyle = "#143a69";
  ctx.fillRect(cardX, qrBoxY, cardW, qrBoxH);

  const qrUrl = `${location.origin}/#/report?case=${encodeURIComponent(caseData.code || caseData.case_id || "")}`;
  try {
    drawQrToCanvas(ctx, qrUrl, cardX + cardW - 205, qrBoxY + 18, 184);
  } catch (e) {
    console.error("QR generation error:", e);
  }

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 30px Inter, Arial, sans-serif";
  ctx.fillText(L.seenHeading, cardX + 28, qrBoxY + 54);
  ctx.font = "500 22px Inter, Arial, sans-serif";
  ctx.fillStyle = "#dbeafe";
  const afterPrompt = wrapCanvasText(ctx, L.scanPrompt, cardX + 28, qrBoxY + 96, cardW - 260, 30);
  ctx.fillStyle = "#fde68a";
  ctx.font = "bold 28px Inter, Arial, sans-serif";
  ctx.fillText(L.helpline, cardX + 28, Math.max(afterPrompt + 14, qrBoxY + 182));

  // Bottom bar
  ctx.textAlign = "center";
  ctx.fillStyle = "#64748b";
  ctx.font = "500 20px Inter, Arial, sans-serif";
  ctx.fillText(L.footer, W / 2, 1418);
}

async function openPosterModal(caseData, initialLang = "en") {
  const existing = document.getElementById("poster-modal");
  if (existing) existing.remove();
  let curLang = initialLang === "hi" ? "hi" : "en";

  const m = document.createElement("div");
  m.id = "poster-modal";
  m.className = "modal";
  m.innerHTML = `<div class="box" style="max-width:600px;text-align:center">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px">
      <h2 style="margin:0">${curLang === "hi" ? "शेयर करने योग्य पोस्टर और QR" : "Shareable Missing Poster + QR"}</h2>
      <div class="lang-switch">
        <button type="button" id="p-en" class="${curLang === "en" ? "on" : ""}">EN</button>
        <button type="button" id="p-hi" class="${curLang === "hi" ? "on" : ""}">हिंदी</button>
      </div>
    </div>
    <div style="background:#e2e8f0;padding:10px;border-radius:12px">
      <canvas id="poster-canvas" style="width:100%;max-width:410px;height:auto;border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.18)"></canvas>
    </div>
    <div class="actions" style="margin-top:14px">
      <button class="btn ok small" id="p-dl">⬇ Download Poster (PNG)</button>
      <button class="btn small" id="p-share">📤 Share / WhatsApp</button>
      <button class="btn ghost small" id="p-close">Close</button>
    </div>
  </div>`;
  document.body.appendChild(m);

  const canvas = m.querySelector("#poster-canvas");
  const draw = async () => {
    await renderMissingPoster(canvas, caseData, curLang);
    m.querySelector("#p-en").classList.toggle("on", curLang === "en");
    m.querySelector("#p-hi").classList.toggle("on", curLang === "hi");
  };
  await draw();

  m.querySelector("#p-en").onclick = () => { curLang = "en"; draw(); };
  m.querySelector("#p-hi").onclick = () => { curLang = "hi"; draw(); };
  m.querySelector("#p-close").onclick = () => m.remove();
  m.onclick = e => { if (e.target === m) m.remove(); };

  const code = caseData.code || caseData.case_id || "case";
  m.querySelector("#p-dl").onclick = () => {
    const a = document.createElement("a");
    a.download = `MPIS_Poster_${code}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  };

  m.querySelector("#p-share").onclick = async () => {
    const reportUrl = `${location.origin}/#/report?case=${encodeURIComponent(code)}`;
    const shareText = curLang === "hi"
      ? `लापता सूचना (${code}): ${caseData.name || ""} (अंतिम स्थान: ${caseData.last_seen_location || "-"})। यदि आपने देखा हो तो तुरंत यहाँ रिपोर्ट करें: ${reportUrl}`
      : `MISSING PERSON ALERT (${code}): ${caseData.name || ""} (Last seen: ${caseData.last_seen_location || "-"}). Report sighting immediately: ${reportUrl}`;

    if (navigator.share && navigator.canShare) {
      try {
        const blob = await new Promise(res => canvas.toBlob(res, "image/png"));
        const file = new File([blob], `MPIS_Poster_${code}.png`, { type: "image/png" });
        if (navigator.canShare({ files: [file] })) {
          await navigator.share({ title: `Missing: ${caseData.name || code}`, text: shareText, files: [file] });
          return;
        }
      } catch (e) {
        if (e.name === "AbortError") return;
      }
    }
    window.open(`https://wa.me/?text=${encodeURIComponent(shareText)}`, "_blank", "noopener,noreferrer");
  };
}
window.openPosterModal = openPosterModal;
window.makeQrMatrix = makeQrMatrix;
