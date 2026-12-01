const { applyTheme } = require("C:/Users/DEBANJAN/.claude/skills/synced/49c5505d-46f6-45ad-8698-237bb1c85d43_ea4e7230-3311-4abd-9f7c-e4081e14ea05/pptx/scripts/apply_theme.js");

const THEME = {
  name: "DataKoala Attrition",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "0E3D7E", lt2: "F2F2F2",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894",
    accent4: "EC4647", accent5: "6A4CE2", accent6: "F2A600",
    hlink: "257DE0", folHlink: "6A4CE2",
  },
};

applyTheme("DataKoala_Employee_Attrition_Prediction.pptx", THEME)
  .then(() => console.log("theme applied"))
  .catch((e) => { console.error(e); process.exit(1); });
