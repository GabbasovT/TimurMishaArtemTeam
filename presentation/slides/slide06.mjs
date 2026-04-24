import { bg, C, footer, image, metric, title } from "../lib/common.mjs";

const ROOT = "/Users/timur/Downloads/optimization methods/TimurMishaArtemTeam";

export async function slide06(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Стоимость итерации и практическая точность", "Оптимизационная точность не всегда равна улучшению тестовой метрики");
  await image(slide, ctx, `${ROOT}/artifacts/figures/microprofile.png`, 64, 150, 530, 330);
  await image(slide, ctx, `${ROOT}/artifacts/figures/prediction_plateau.png`, 654, 150, 540, 330);
  metric(slide, ctx, 122, 520, "Wolfe", "съедает заметную долю NCG/L-BFGS", C.orange);
  metric(slide, ctx, 458, 520, "≈84.3%", "final test accuracy на a9a", C.teal);
  metric(slide, ctx, 794, 520, "k ≈ 6", "качество вышло на плато", C.blue);
  footer(slide, ctx, 6);
  return slide;
}
