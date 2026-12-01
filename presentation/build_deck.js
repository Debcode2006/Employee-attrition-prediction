const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const pptxgen = require("pptxgenjs");
const Fi = require("react-icons/fi");

// ---------------------------------------------------------------------------
// Palette: the dataviz skill's validated default, same as scripts/viz_style.py
// so the deck matches reports/figures/ exactly.
// ---------------------------------------------------------------------------
const COLORS = {
  ink: "191919",
  secondary: "666666",
  white: "FFFFFF",
  navy: "0E3D7E",
  surfaceAlt: "F2F2F2",
  gridline: "E7E7E7",
  blue: "257DE0",
  orange: "F47230",
  aqua: "00B894",
  yellow: "F2A600",
  magenta: "EE7FAC",
  green: "008A17",
  violet: "6A4CE2",
  red: "EC4647",
  grayBar: "C2C2C2",
};
const FONT = "Calibri";

const THEME = {
  name: "DataKoala Attrition",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: COLORS.ink, lt1: COLORS.white, dk2: COLORS.navy, lt2: COLORS.surfaceAlt,
    accent1: COLORS.blue, accent2: COLORS.orange, accent3: COLORS.aqua,
    accent4: COLORS.red, accent5: COLORS.violet, accent6: COLORS.yellow,
    hlink: COLORS.blue, folHlink: COLORS.violet,
  },
};

const FIG = "../reports/figures"; // relative to this script's cwd when run (presentation/)
const ASSETS = "assets";

// ---------------------------------------------------------------------------
// Icons: rendered once via react-icons -> SVG -> PNG (sharp), cached by name.
// ---------------------------------------------------------------------------
const ICON_NAMES = [
  "FiList", "FiCompass", "FiDatabase", "FiClock", "FiTrendingUp", "FiUsers",
  "FiFilter", "FiGrid", "FiSettings", "FiTarget", "FiCheckCircle", "FiEye",
  "FiBarChart2", "FiAward", "FiSearch", "FiXCircle", "FiTag", "FiHash", "FiLock",
  "FiAlertTriangle",
];

async function renderIcon(name) {
  const Component = Fi[name];
  const svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(Component, { size: 256, color: "#FFFFFF" })
  );
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function buildIconCache() {
  const cache = {};
  for (const name of ICON_NAMES) {
    cache[name] = await renderIcon(name);
  }
  return cache;
}

// ---------------------------------------------------------------------------
// Layout constants
// ---------------------------------------------------------------------------
const PAGE_W = 13.33, PAGE_H = 7.5;
const MARGIN = 0.5;
const TITLE_Y = 0.42, TITLE_ICON_D = 0.56;
const CONTENT_TOP = 1.5;
const FOOTER_Y = 7.12;

let ICONS = {};

function addIconCircle(slide, { x, y, d = TITLE_ICON_D, bg, icon }) {
  slide.addShape("ellipse", { x, y, w: d, h: d, fill: { color: bg }, line: { type: "none" } });
  const sz = d * 0.52;
  const off = (d - sz) / 2;
  slide.addImage({ data: ICONS[icon], x: x + off, y: y + off, w: sz, h: sz });
}

function addSlideTitle(slide, { icon, title, dark = false }) {
  addIconCircle(slide, { x: MARGIN, y: TITLE_Y, bg: dark ? COLORS.orange : COLORS.blue, icon });
  slide.addText(title, {
    x: MARGIN + TITLE_ICON_D + 0.22, y: TITLE_Y - 0.06, w: PAGE_W - MARGIN * 2 - TITLE_ICON_D - 0.22, h: 0.7,
    fontSize: 26, bold: true, color: dark ? COLORS.white : COLORS.ink, fontFace: FONT,
    align: "left", valign: "middle", margin: 0, isTextBox: true,
  });
}

function addFooter(slide, pageNum, dark = false) {
  slide.addText("DATAKOALA  ·  EMPLOYEE ATTRITION PREDICTION", {
    x: MARGIN, y: FOOTER_Y, w: 8, h: 0.3, fontSize: 9, color: dark ? "9FB6D9" : COLORS.secondary,
    fontFace: FONT, charSpacing: 1, align: "left", margin: 0, isTextBox: true,
  });
  slide.addText(String(pageNum), {
    x: PAGE_W - MARGIN - 0.6, y: FOOTER_Y, w: 0.6, h: 0.3, fontSize: 9,
    color: dark ? "9FB6D9" : COLORS.secondary, fontFace: FONT, align: "right", margin: 0, isTextBox: true,
  });
}

function contentSlide(pres, pageNum) {
  const slide = pres.addSlide();
  slide.background = { color: COLORS.white };
  addFooter(slide, pageNum, false);
  return slide;
}

function darkSlide(pres, pageNum) {
  const slide = pres.addSlide();
  slide.background = { color: COLORS.navy };
  addFooter(slide, pageNum, true);
  return slide;
}

function addStat(slide, { x, y, w, value, label, color = COLORS.blue, valueSize = 30 }) {
  slide.addText(value, {
    x, y, w, h: 0.55, fontSize: valueSize, bold: true, color, fontFace: FONT,
    align: "left", margin: 0, isTextBox: true,
  });
  slide.addText(label, {
    x, y: y + 0.52, w, h: 0.55, fontSize: 11, color: COLORS.secondary, fontFace: FONT,
    align: "left", margin: 0, isTextBox: true, valign: "top",
  });
}

function addCard(slide, { x, y, w, h, fill = COLORS.surfaceAlt }) {
  slide.addShape("roundRect", {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" },
  });
}

function bulletText(slide, items, opts) {
  const paras = items.map((t, i) => ({
    text: t,
    options: { bullet: { code: "25CF", indent: 14 }, breakLine: i < items.length - 1 },
  }));
  slide.addText(paras, { fontFace: FONT, color: COLORS.ink, align: "left", valign: "top", margin: 0, isTextBox: true, ...opts });
}

// ---------------------------------------------------------------------------
async function build() {
  ICONS = await buildIconCache();

  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

  // ===== Slide 1 — Title =====
  {
    const slide = pres.addSlide();
    slide.background = { color: COLORS.navy };
    slide.addShape("ellipse", {
      x: 9.6, y: -2.6, w: 6.5, h: 6.5, fill: { type: "none" },
      line: { color: "2E5A9E", width: 1.5 },
    });
    slide.addShape("ellipse", {
      x: 10.9, y: -1.3, w: 3.9, h: 3.9, fill: { type: "none" },
      line: { color: "2E5A9E", width: 1.5 },
    });
    addIconCircle(slide, { x: 0.9, y: 1.15, d: 0.62, bg: COLORS.orange, icon: "FiTrendingUp" });
    slide.addText("DATAKOALA", {
      x: 1.68, y: 1.12, w: 5, h: 0.5, fontSize: 15, bold: true, color: COLORS.orange,
      fontFace: FONT, charSpacing: 3, align: "left", valign: "middle", margin: 0, isTextBox: true,
    });
    slide.addText("Employee Attrition Prediction", {
      x: 0.9, y: 2.85, w: 11.4, h: 1.5, fontSize: 46, bold: true, color: COLORS.white,
      fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    slide.addText("Anticipating workforce attrition with a tuned gradient boosting model", {
      x: 0.9, y: 3.95, w: 10.2, h: 0.6, fontSize: 19, color: "CADCFC",
      fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    slide.addText("IBM HR ANALYTICS DATASET   ·   SCIKIT-LEARN GRADIENTBOOSTINGCLASSIFIER   ·   70 / 15 / 15 SPLIT", {
      x: 0.9, y: 6.55, w: 11, h: 0.4, fontSize: 11, color: "7FA3D1",
      fontFace: FONT, charSpacing: 1, align: "left", margin: 0, isTextBox: true,
    });
  }

  // ===== Slide 2 — Contents =====
  {
    const s = contentSlide(pres, 2);
    addSlideTitle(s, { icon: "FiList", title: "Where We're Headed" });
    const items = [
      ["01", "The Problem & Approach", "Slide 3"],
      ["02", "Exploring the Workforce Data", "Slides 4–7"],
      ["03", "Engineering Leak-Free Features", "Slide 8"],
      ["04", "Designing a Rigorous Evaluation", "Slide 9"],
      ["05", "Building & Tuning the Model", "Slides 10–11"],
      ["06", "Results, Interpretation & Benchmarks", "Slides 12–14"],
      ["07", "Conclusion", "Slide 15"],
    ];
    const colW = 5.6, rowH = 0.95;
    items.forEach((item, i) => {
      const col = i < 4 ? 0 : 1;
      const row = i < 4 ? i : i - 4;
      const x = MARGIN + col * (colW + 0.55);
      const y = CONTENT_TOP + 0.15 + row * rowH;
      slide_addRoadmapRow(s, x, y, colW, item);
    });
  }

  // ===== Slide 3 — Objective & Methodology =====
  {
    const s = contentSlide(pres, 3);
    addSlideTitle(s, { icon: "FiCompass", title: "One Fixed Model, A Disciplined Process" });
    s.addText(
      "Goal: predict individual employee attrition risk from HR records. scikit-learn's GradientBoostingClassifier is the fixed model family throughout — every step below builds toward evaluating that one model honestly.",
      { x: MARGIN, y: CONTENT_TOP, w: PAGE_W - MARGIN * 2, h: 0.7, fontSize: 14.5, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true }
    );
    const steps = [
      ["FiSearch", "Explore", "Understand drivers & imbalance"],
      ["FiFilter", "Prepare Features", "Leak-free encoding pipeline"],
      ["FiSettings", "Train & Tune", "RandomizedSearchCV, 5-fold CV"],
      ["FiTarget", "Select Threshold", "Chosen on validation data only"],
      ["FiCheckCircle", "Evaluate Once", "Test set scored a single time"],
    ];
    const n = steps.length;
    const gap = 0.35;
    const cardW = (PAGE_W - MARGIN * 2 - gap * (n - 1)) / n;
    const cardY = 2.75, cardH = 2.9;
    steps.forEach((step, i) => {
      const x = MARGIN + i * (cardW + gap);
      addCard(s, { x, y: cardY, w: cardW, h: cardH });
      addIconCircle(s, { x: x + cardW / 2 - 0.3, y: cardY + 0.35, d: 0.6, bg: COLORS.blue, icon: step[0] });
      s.addText(String(i + 1), {
        x: x + cardW - 0.5, y: cardY + 0.12, w: 0.4, h: 0.4, fontSize: 13, bold: true,
        color: COLORS.grayBar, fontFace: FONT, align: "right", margin: 0, isTextBox: true,
      });
      s.addText(step[1], {
        x: x + 0.15, y: cardY + 1.15, w: cardW - 0.3, h: 0.5, fontSize: 14.5, bold: true,
        color: COLORS.ink, fontFace: FONT, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(step[2], {
        x: x + 0.15, y: cardY + 1.65, w: cardW - 0.3, h: 1.0, fontSize: 11, color: COLORS.secondary,
        fontFace: FONT, align: "center", margin: 0, isTextBox: true, valign: "top",
      });
      if (i < n - 1) {
        s.addText("→", {
          x: x + cardW + 0.02, y: cardY + cardH / 2 - 0.25, w: gap - 0.04, h: 0.5,
          fontSize: 18, color: COLORS.grayBar, fontFace: FONT, align: "center", margin: 0, isTextBox: true,
        });
      }
    });
    s.addText(
      "Other algorithms appear only as an untuned benchmark for context (Slide 14) — they never replace this fixed model.",
      { x: MARGIN, y: cardY + cardH + 0.3, w: PAGE_W - MARGIN * 2, h: 0.4, fontSize: 11.5, italic: true,
        color: COLORS.secondary, fontFace: FONT, align: "left", margin: 0, isTextBox: true }
    );
  }

  // ===== Slide 4 — Dataset Overview =====
  {
    const s = contentSlide(pres, 4);
    addSlideTitle(s, { icon: "FiDatabase", title: "1,470 Employees, One Rare Outcome" });
    const statX = MARGIN, statW = 3.6;
    addStat(s, { x: statX, y: CONTENT_TOP + 0.3, w: statW, value: "1,470", label: "EMPLOYEE RECORDS", color: COLORS.blue });
    addStat(s, { x: statX, y: CONTENT_TOP + 1.6, w: statW, value: "35", label: "HR ATTRIBUTES PER EMPLOYEE", color: COLORS.blue });
    addStat(s, { x: statX, y: CONTENT_TOP + 2.9, w: statW, value: "16.1%", label: "OBSERVED ATTRITION RATE (237 OF 1,470)", color: COLORS.orange, valueSize: 34 });
    addCard(s, { x: statX, y: CONTENT_TOP + 4.15, w: statW, h: 1.35 });
    s.addText(
      "Majority-class accuracy is already 83.9% — predicting “No” for everyone. Raw accuracy alone can't show whether a model has learned anything; ROC-AUC, PR-AUC and recall on “Yes” matter more.",
      { x: statX + 0.2, y: CONTENT_TOP + 4.28, w: statW - 0.4, h: 1.1, fontSize: 11, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true, valign: "top" }
    );
    s.addImage({ data: imgData(`${FIG}/eda/target_balance.png`), x: 5.3, y: CONTENT_TOP + 0.15, w: 6.1, h: 6.1 / 1.243 });
  }

  // ===== Slide 5 — EDA: Work patterns =====
  {
    const s = contentSlide(pres, 5);
    addSlideTitle(s, { icon: "FiClock", title: "Overtime Is the Strongest Single Driver We Observe" });
    const w = 5.9, y = CONTENT_TOP + 0.05;
    s.addImage({ data: imgData(`${FIG}/eda/attrition_rate_by_OverTime.png`), x: MARGIN, y, w, h: w / 1.705 });
    s.addImage({ data: imgData(`${FIG}/eda/attrition_rate_by_BusinessTravel.png`), x: MARGIN + w + 0.4, y, w, h: w / 1.96 });
    bulletText(s, [
      "Employees who work overtime leave about 3x as often as those who don't — 30.5% vs 10.4%.",
      "Frequent travelers attrite at 24.9%, compared with 8.0% for those who rarely or never travel.",
      "These are observed associations in this dataset, not proof that either factor causes attrition.",
    ], { x: MARGIN, y: y + w / 1.705 + 0.3, w: PAGE_W - MARGIN * 2, h: 1.3, fontSize: 13 });
  }

  // ===== Slide 6 — EDA: correlation ranking =====
  {
    const s = contentSlide(pres, 6);
    addSlideTitle(s, { icon: "FiTrendingUp", title: "Tenure, Seniority and Income Move Together Against Attrition" });
    const h = 5.3, w = h * 1.016;
    s.addImage({ data: imgData(`${FIG}/eda/numeric_target_correlation.png`), x: MARGIN, y: CONTENT_TOP, w, h });
    const cardX = MARGIN + w + 0.4, cardW = PAGE_W - MARGIN - cardX;
    addCard(s, { x: cardX, y: CONTENT_TOP + 0.1, w: cardW, h: 5.1 });
    bulletText(s, [
      "Strongest negative correlations: TotalWorkingYears, JobLevel, YearsInCurrentRole, MonthlyIncome, Age.",
      "More experienced, senior, better-paid employees leave less often in this data.",
      "Mild positive correlations: DistanceFromHome, NumCompaniesWorked.",
      "Correlation describes association, not causation — no intervention is implied.",
    ], { x: cardX + 0.25, y: CONTENT_TOP + 0.35, w: cardW - 0.5, h: 4.6, fontSize: 12.5 });
  }

  // ===== Slide 7 — EDA: Job role =====
  {
    const s = contentSlide(pres, 7);
    addSlideTitle(s, { icon: "FiUsers", title: "Attrition Risk Varies Sharply by Job Role" });
    const h = 5.3, w = h * 1.298;
    s.addImage({ data: imgData(`${FIG}/eda/attrition_rate_by_JobRole.png`), x: MARGIN, y: CONTENT_TOP, w, h });
    const cardX = MARGIN + w + 0.35, cardW = PAGE_W - MARGIN - cardX;
    addCard(s, { x: cardX, y: CONTENT_TOP + 0.6, w: cardW, h: 4.0 });
    bulletText(s, [
      "Sales Representative: 39.8% attrition — the highest of any role.",
      "Research Director: 2.5% — the lowest, a roughly 16x spread.",
      "Employees with no stock options (Level 0) leave at 24.4%, versus 7.6–9.4% for those with any allocation.",
    ], { x: cardX + 0.25, y: CONTENT_TOP + 0.85, w: cardW - 0.5, h: 3.5, fontSize: 12.5 });
  }

  // ===== Slide 8 — Feature preparation pipeline =====
  {
    const s = contentSlide(pres, 8);
    addSlideTitle(s, { icon: "FiFilter", title: "A Preprocessing Pipeline With No Leakage" });
    const steps = [
      ["FiXCircle", "Drop", "EmployeeNumber (ID) and 3 constant columns carry no signal"],
      ["FiTag", "One-Hot Encode", "7 nominal fields: BusinessTravel, Department, JobRole, OverTime, etc."],
      ["FiHash", "Keep Numeric As-Is", "No scaling needed — a tree-based model splits on raw values"],
      ["FiLock", "Fit Inside a Pipeline", "ColumnTransformer is fit on the training split only"],
    ];
    const n = steps.length, gap = 0.35;
    const cardW = (PAGE_W - MARGIN * 2 - gap * (n - 1)) / n;
    const cardY = CONTENT_TOP + 0.3, cardH = 3.6;
    steps.forEach((step, i) => {
      const x = MARGIN + i * (cardW + gap);
      addCard(s, { x, y: cardY, w: cardW, h: cardH });
      addIconCircle(s, { x: x + cardW / 2 - 0.3, y: cardY + 0.3, d: 0.6, bg: COLORS.blue, icon: step[0] });
      s.addText(step[1], {
        x: x + 0.15, y: cardY + 1.1, w: cardW - 0.3, h: 0.5, fontSize: 14.5, bold: true,
        color: COLORS.ink, fontFace: FONT, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(step[2], {
        x: x + 0.18, y: cardY + 1.65, w: cardW - 0.36, h: 1.8, fontSize: 11.5, color: COLORS.secondary,
        fontFace: FONT, align: "center", margin: 0, isTextBox: true, valign: "top",
      });
      if (i < n - 1) {
        s.addText("→", {
          x: x + cardW + 0.02, y: cardY + cardH / 2 - 0.25, w: gap - 0.04, h: 0.5,
          fontSize: 18, color: COLORS.grayBar, fontFace: FONT, align: "center", margin: 0, isTextBox: true,
        });
      }
    });
    s.addText(
      "The result: the same encoder never sees validation or test rows before they are scored — categories are learned strictly from training data, inside the model Pipeline itself.",
      { x: MARGIN, y: cardY + cardH + 0.35, w: PAGE_W - MARGIN * 2, h: 0.6, fontSize: 13, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true }
    );
  }

  // ===== Slide 9 — Evaluation design: 70/15/15 split =====
  {
    const s = contentSlide(pres, 9);
    addSlideTitle(s, { icon: "FiGrid", title: "Train, Validate and Test Never Mix" });
    const totalW = PAGE_W - MARGIN * 2;
    const barY = CONTENT_TOP + 0.5, barH = 1.1;
    const parts = [
      { frac: 0.70, color: COLORS.blue, label: "TRAIN — 70%", sub: "1,028 rows" },
      { frac: 0.15, color: COLORS.orange, label: "VALIDATION — 15%", sub: "221 rows" },
      { frac: 0.15, color: COLORS.aqua, label: "TEST — 15%", sub: "221 rows" },
    ];
    let cx = MARGIN;
    const gap = 0.08;
    parts.forEach((p) => {
      const w = totalW * p.frac - gap;
      s.addShape("roundRect", { x: cx, y: barY, w, h: barH, rectRadius: 0.06, fill: { color: p.color }, line: { type: "none" } });
      s.addText(p.label, { x: cx, y: barY + 0.12, w, h: 0.4, fontSize: 15, bold: true, color: COLORS.white, fontFace: FONT, align: "center", margin: 0, isTextBox: true });
      s.addText(p.sub, { x: cx, y: barY + 0.55, w, h: 0.35, fontSize: 11.5, color: COLORS.white, fontFace: FONT, align: "center", margin: 0, isTextBox: true });
      cx += w + gap;
    });
    s.addText("Stratified split (random_state = 42): the ~84% / 16% class ratio holds in all three parts.", {
      x: MARGIN, y: barY + barH + 0.2, w: totalW, h: 0.4, fontSize: 12, italic: true, color: COLORS.secondary,
      fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    const roleY = barY + barH + 0.85, roleH = 2.6;
    const roles = [
      ["FiSettings", "Hyperparameter search", "5-fold cross-validation runs entirely inside this 70% — the model never sees validation or test rows while tuning."],
      ["FiTarget", "Threshold selection", "After training, the decision threshold is chosen by scanning this set once — never the test set."],
      ["FiCheckCircle", "Final reporting", "Scored exactly once, after every modeling decision is already locked in. These are the numbers on Slides 12 and 14."],
    ];
    const rw = (totalW - 0.6) / 3;
    roles.forEach((r, i) => {
      const x = MARGIN + i * (rw + 0.3);
      addCard(s, { x, y: roleY, w: rw, h: roleH });
      addIconCircle(s, { x: x + 0.25, y: roleY + 0.25, d: 0.5, bg: parts[i].color, icon: r[0] });
      s.addText(r[1], { x: x + 0.9, y: roleY + 0.25, w: rw - 1.1, h: 0.55, fontSize: 13, bold: true, color: COLORS.ink, fontFace: FONT, align: "left", valign: "middle", margin: 0, isTextBox: true });
      s.addText(r[2], { x: x + 0.25, y: roleY + 0.95, w: rw - 0.5, h: roleH - 1.1, fontSize: 11, color: COLORS.secondary, fontFace: FONT, align: "left", valign: "top", margin: 0, isTextBox: true });
    });
  }

  // ===== Slide 10 — Tuning + class weighting =====
  {
    const s = contentSlide(pres, 10);
    addSlideTitle(s, { icon: "FiSettings", title: "Tuning Helped; Class Weighting Did Not" });
    const halfW = (PAGE_W - MARGIN * 2 - 0.4) / 2;
    const leftX = MARGIN, rightX = MARGIN + halfW + 0.4;
    const imgW = halfW, imgY = CONTENT_TOP;
    s.addImage({ data: imgData(`${ASSETS}/tuning_comparison.png`), x: leftX, y: imgY, w: imgW, h: imgW / 1.319 });
    s.addImage({ data: imgData(`${ASSETS}/weighting_comparison.png`), x: rightX, y: imgY, w: imgW, h: imgW / 1.349 });
    const textY = imgY + imgW / 1.319 + 0.15;
    s.addText("RandomizedSearchCV · 40 configurations · 5-fold CV on training data only. Best: n_estimators=300, learning_rate=0.05, max_depth=2.", {
      x: leftX, y: textY, w: imgW, h: 0.9, fontSize: 11.5, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    s.addText("Balanced sample weighting was adopted only if it would raise CV ranking quality (ROC-AUC / PR-AUC). It lowered both, so the final model stays unweighted.", {
      x: rightX, y: textY, w: imgW, h: 0.9, fontSize: 11.5, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
  }

  // ===== Slide 11 — Threshold selection =====
  {
    const s = contentSlide(pres, 11);
    addSlideTitle(s, { icon: "FiTarget", title: "The Decision Threshold Is Chosen on Validation Data Alone" });
    const w = 7.1, h = w / 1.426;
    s.addImage({ data: imgData(`${ASSETS}/threshold_tradeoff.png`), x: MARGIN, y: CONTENT_TOP, w, h });
    const cardX = MARGIN + w + 0.35, cardW = PAGE_W - MARGIN - cardX;
    addCard(s, { x: cardX, y: CONTENT_TOP, w: cardW, h: h });
    s.addText("VALIDATION SET — NEVER TEST", {
      x: cardX + 0.25, y: CONTENT_TOP + 0.25, w: cardW - 0.5, h: 0.35, fontSize: 10.5, bold: true,
      color: COLORS.orange, fontFace: FONT, charSpacing: 1, align: "left", margin: 0, isTextBox: true,
    });
    s.addText("F1 (Yes) peaks at t = 0.35", {
      x: cardX + 0.25, y: CONTENT_TOP + 0.65, w: cardW - 0.5, h: 0.5, fontSize: 17, bold: true,
      color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    const rows = [
      ["Threshold", "Precision", "Recall", "F1"],
      ["0.50 (default)", "0.74", "0.39", "0.51"],
      ["0.35 (chosen)", "0.69", "0.56", "0.62"],
    ];
    s.addTable(rows, {
      x: cardX + 0.25, y: CONTENT_TOP + 1.3, w: cardW - 0.5, h: 1.1,
      fontFace: FONT, fontSize: 11.5, color: COLORS.ink, border: { type: "solid", color: COLORS.gridline, pt: 0.75 },
      fill: { color: COLORS.white }, autoPage: false,
      rowH: 0.36,
    });
    s.addText("All three numbers above come from the validation set — used here only to pick the threshold, never to judge final performance.", {
      x: cardX + 0.25, y: CONTENT_TOP + 2.6, w: cardW - 0.5, h: h - 2.6, fontSize: 11, italic: true,
      color: COLORS.secondary, fontFace: FONT, align: "left", valign: "top", margin: 0, isTextBox: true,
    });
  }

  // ===== Slide 12 — Final test results =====
  {
    const s = contentSlide(pres, 12);
    addSlideTitle(s, { icon: "FiCheckCircle", title: "Final Performance on the Held-Out Test Set" });
    s.addShape("roundRect", {
      x: PAGE_W - MARGIN - 2.6, y: TITLE_Y + 0.02, w: 2.6, h: 0.42, rectRadius: 0.21,
      fill: { color: COLORS.navy }, line: { type: "none" },
    });
    s.addText("TEST SET — SCORED ONCE", {
      x: PAGE_W - MARGIN - 2.6, y: TITLE_Y + 0.02, w: 2.6, h: 0.42, fontSize: 10, bold: true,
      color: COLORS.white, fontFace: FONT, charSpacing: 0.5, align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    const stats = [
      ["0.832", "ROC-AUC"], ["0.577", "PR-AUC"], ["85.1%", "ACCURACY (VS. 83.7% BASELINE)"], ["41.7%", "RECALL ON LEAVERS (15 OF 36)"],
    ];
    const statW = (PAGE_W - MARGIN * 2 - 0.3 * 3) / 4;
    stats.forEach((st, i) => {
      const x = MARGIN + i * (statW + 0.3);
      addStat(s, { x, y: CONTENT_TOP + 0.1, w: statW, value: st[0], label: st[1], color: COLORS.blue, valueSize: 30 });
    });
    const tableY = CONTENT_TOP + 1.5;
    const tableW = 6.6;
    s.addText("At the chosen threshold vs. the 0.5 default (both on the test set)", {
      x: MARGIN, y: tableY, w: tableW, h: 0.35, fontSize: 12.5, bold: true, color: COLORS.ink, fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    const rows = [
      ["Threshold", "Accuracy", "Precision", "Recall", "F1"],
      ["0.50 (default)", "86.4%", "0.80", "0.22", "0.35"],
      ["0.35 (chosen)", "85.1%", "0.56", "0.42", "0.48"],
    ];
    s.addTable(rows, {
      x: MARGIN, y: tableY + 0.45, w: tableW, h: 1.1,
      fontFace: FONT, fontSize: 12, color: COLORS.ink, border: { type: "solid", color: COLORS.gridline, pt: 0.75 },
      fill: { color: COLORS.white }, autoPage: false, rowH: 0.37,
    });
    s.addText("Lower precision, higher recall and F1 — the validation-chosen threshold catches more true leavers (15 vs. 8 of 36) at the cost of more false alarms.", {
      x: MARGIN, y: tableY + 1.7, w: tableW, h: 0.9, fontSize: 11.5, italic: true, color: COLORS.secondary,
      fontFace: FONT, align: "left", valign: "top", margin: 0, isTextBox: true,
    });
    const imgH = 3.6, imgW = imgH * 0.96;
    s.addImage({ data: imgData(`${ASSETS}/confusion_matrix_clean.png`), x: PAGE_W - MARGIN - imgW, y: tableY, w: imgW, h: imgH });
  }

  // ===== Slide 13 — Interpretability =====
  {
    const s = contentSlide(pres, 13);
    addSlideTitle(s, { icon: "FiEye", title: "What the Model Actually Relies On" });
    const w = 5.85, y = CONTENT_TOP;
    s.addImage({ data: imgData(`${ASSETS}/feature_importance_clean.png`), x: MARGIN, y, w, h: w / 1.495 });
    s.addImage({ data: imgData(`${ASSETS}/permutation_importance_clean.png`), x: MARGIN + w + 0.35, y, w, h: w / 1.517 });
    bulletText(s, [
      "Built-in importance (left) splits OverTime's signal across its two one-hot columns, understating it at a glance.",
      "Permutation importance (right) — measured on validation data the model never trained on — shows OverTime alone as the single strongest driver.",
      "Both are consistent with the EDA finding on Slide 5: overtime employees attrite roughly 3x as often.",
    ], { x: MARGIN, y: y + w / 1.495 + 0.25, w: PAGE_W - MARGIN * 2, h: 1.3, fontSize: 12.5 });
  }

  // ===== Slide 14 — Benchmark =====
  {
    const s = contentSlide(pres, 14);
    addSlideTitle(s, { icon: "FiBarChart2", title: "Benchmarked Against Other Algorithms, Untuned" });
    const h = 4.6, w = h * 1.925;
    s.addImage({ data: imgData(`${FIG}/benchmark_roc_auc.png`), x: (PAGE_W - w) / 2, y: CONTENT_TOP, w, h });
    bulletText(s, [
      "All five models share the same split and preprocessing; only the primary GBM was tuned — a fair “out of the box” comparison, not a competing model search.",
      "Logistic Regression edges ahead untuned (0.838 vs. 0.783) — but tuning closed most of that gap for the primary model (0.832 on test), so the shortfall was mostly “untuned,” not intrinsic to gradient boosting here.",
    ], { x: MARGIN, y: CONTENT_TOP + h + 0.2, w: PAGE_W - MARGIN * 2, h: 1.1, fontSize: 12.5 });
  }

  // ===== Slide 15 — Conclusion (dark) =====
  {
    const s = darkSlide(pres, 15);
    addSlideTitle(s, { icon: "FiAward", title: "Key Takeaways", dark: true });
    const sections = [
      ["FiTrendingUp", "Performance", [
        "Tuned GradientBoostingClassifier reaches 0.832 test ROC-AUC and 0.577 PR-AUC — clearly ahead of the 83.7% majority-class floor.",
        "A validation-chosen threshold (0.35) lifts recall on leavers from 22% to 42%, at a deliberate, visible cost in precision.",
      ]],
      ["FiSearch", "Findings", [
        "Overtime, tenure, seniority, income and job role are the clearest attrition signals in this workforce.",
        "Permutation importance confirms overtime as the single strongest driver the model relies on.",
      ]],
      ["FiAlertTriangle", "Limitations", [
        "The test set holds only 36 leavers — exact precision/recall are estimates, not population-level truths.",
        "Benchmark models were not tuned; no resampling technique was tried beyond the (rejected) class-weighting test.",
      ]],
    ];
    const colTop = CONTENT_TOP + 0.75;
    const colW = (PAGE_W - MARGIN * 2 - 0.6) / 3;
    sections.forEach((sec, i) => {
      const x = MARGIN + i * (colW + 0.3);
      addIconCircle(s, { x, y: colTop, d: 0.5, bg: COLORS.orange, icon: sec[0] });
      s.addText(sec[1].toUpperCase(), {
        x: x + 0.65, y: colTop, w: colW - 0.65, h: 0.5, fontSize: 14, bold: true, color: COLORS.orange,
        fontFace: FONT, charSpacing: 1, align: "left", valign: "middle", margin: 0, isTextBox: true,
      });
      bulletText(s, sec[2], {
        x, y: colTop + 0.85, w: colW, h: 3.5, fontSize: 13.5, color: COLORS.white,
      });
    });
  }

  // ===== Slide 16 — Thank you =====
  {
    const s = pres.addSlide();
    s.background = { color: COLORS.navy };
    s.addShape("ellipse", { x: -2.2, y: 4.2, w: 6.2, h: 6.2, fill: { type: "none" }, line: { color: "2E5A9E", width: 1.5 } });
    addIconCircle(s, { x: PAGE_W / 2 - 0.4, y: 2.3, d: 0.8, bg: COLORS.orange, icon: "FiTrendingUp" });
    s.addText("Thank You", {
      x: 0, y: 3.35, w: PAGE_W, h: 1.0, fontSize: 44, bold: true, color: COLORS.white,
      fontFace: FONT, align: "center", margin: 0, isTextBox: true,
    });
    s.addText("DataKoala  ·  Employee Attrition Prediction", {
      x: 0, y: 4.35, w: PAGE_W, h: 0.5, fontSize: 15, color: "CADCFC",
      fontFace: FONT, align: "center", margin: 0, isTextBox: true,
    });
  }

  function imgData(p) {
    const fs = require("fs");
    const buf = fs.readFileSync(p);
    return "image/png;base64," + buf.toString("base64");
  }

  function slide_addRoadmapRow(s, x, y, w, item) {
    s.addShape("ellipse", { x, y, w: 0.55, h: 0.55, fill: { color: COLORS.blue }, line: { type: "none" } });
    s.addText(item[0], {
      x, y, w: 0.55, h: 0.55, fontSize: 15, bold: true, color: COLORS.white, fontFace: FONT,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    s.addText(item[1], {
      x: x + 0.75, y: y - 0.03, w: w - 0.75, h: 0.4, fontSize: 15, bold: true, color: COLORS.ink,
      fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
    s.addText(item[2], {
      x: x + 0.75, y: y + 0.33, w: w - 0.75, h: 0.3, fontSize: 11, color: COLORS.secondary,
      fontFace: FONT, align: "left", margin: 0, isTextBox: true,
    });
  }

  await pres.writeFile({ fileName: "DataKoala_Employee_Attrition_Prediction.pptx" });
  console.log("written");
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
