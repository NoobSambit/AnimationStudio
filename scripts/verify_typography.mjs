#!/usr/bin/env node
/**
 * Render assets/typography-check/index.html in headless Chromium,
 * verify @font-face loading, Unicode NFC integrity, zero missing-glyph boxes,
 * and bounding-box geometry inside the 9:16 safe zone.
 */
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const require = createRequire(import.meta.url);
const playwrightPath = "/home/noobsambit/.npm/_npx/e41f203b7505f1fb/node_modules/playwright";
const { chromium } = require(playwrightPath);

const htmlPath = resolve("/home/noobsambit/Projects/AnimationStudio/assets/typography-check/index.html");
const pngOut = resolve("/home/noobsambit/Projects/AnimationStudio/assets/typography-check/shaping-check-9x16.png");
const reportOut = resolve("/home/noobsambit/Projects/AnimationStudio/assets/typography-check/shaping-report.json");

const executablePath =
  "/home/noobsambit/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell";

const browser = await chromium.launch({
  executablePath,
  headless: true,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});

try {
  const page = await browser.newPage({ viewport: { width: 1080, height: 1920 }, deviceScaleFactor: 1 });
  await page.goto(`file://${htmlPath}`, { waitUntil: "networkidle" });
  await page.evaluate(() => document.fonts.ready);

  const metrics = await page.evaluate(() => {
    const fonts = [...document.fonts].map((f) => ({
      family: f.family,
      weight: f.weight,
      status: f.status,
    }));

    const ids = ["hi-sample", "hi-conjuncts", "hi-nfc", "bn-sample", "bn-conjuncts", "bn-nfc"];
    const elements = ids.map((id) => {
      const el = document.getElementById(id);
      const rect = el.getBoundingClientRect();
      const text = el.innerText;
      const isNFC = text === text.normalize("NFC");
      const hasReplacement = text.includes("\uFFFD");
      const style = getComputedStyle(el);
      return {
        id,
        fontFamily: style.fontFamily,
        fontSize: style.fontSize,
        isNFC,
        hasReplacement,
        rect: {
          x: Math.round(rect.x),
          y: Math.round(rect.y),
          width: Math.round(rect.width),
          height: Math.round(rect.height),
          right: Math.round(rect.right),
          bottom: Math.round(rect.bottom),
        },
        inSafeZone9x16: rect.left >= 120 && rect.right <= 888 && rect.top >= 288 && rect.bottom <= 1248,
      };
    });

    // Check actual cluster widths (conjuncts must be narrower than decomposed sequence)
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    ctx.font = '700 46px "Noto Sans Devanagari"';
    const hiConjWidth = ctx.measureText("क्ष").width;
    const hiDecompWidth = ctx.measureText("कष").width;
    ctx.font = '700 46px "Noto Sans Bengali"';
    const bnConjWidth = ctx.measureText("ক্ষ").width;
    const bnDecompWidth = ctx.measureText("কষ").width;

    return {
      fontsLoadedCount: fonts.filter((f) => f.status === "loaded").length,
      fontsTotalCount: fonts.length,
      fonts,
      shapingProbes: {
        devanagari_kssa_width: Number(hiConjWidth.toFixed(2)),
        devanagari_ka_ssa_width: Number(hiDecompWidth.toFixed(2)),
        devanagari_ligature_shaped: hiConjWidth < hiDecompWidth,
        bengali_kkha_width: Number(bnConjWidth.toFixed(2)),
        bengali_ka_ssa_width: Number(bnDecompWidth.toFixed(2)),
        bengali_ligature_shaped: bnConjWidth < bnDecompWidth,
      },
      elements,
    };
  });

  await page.screenshot({ path: pngOut });
  writeFileSync(reportOut, JSON.stringify(metrics, null, 2), "utf-8");
  console.log(JSON.stringify(metrics, null, 2));
} finally {
  await browser.close();
}
