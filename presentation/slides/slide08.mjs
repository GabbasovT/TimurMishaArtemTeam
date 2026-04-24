import { bg, bullet, C, footer, image, metric, title } from "../lib/common.mjs";

const ROOT = "/Users/timur/Downloads/optimization methods/TimurMishaArtemTeam";

export async function slide08(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Trust region без L2-регуляризации", "lambda = 0 убирает гарантированную сильную выпуклость, но ST остается устойчивым");
  await image(slide, ctx, `${ROOT}/artifacts/figures/track_ml_no_l2.png`, 78, 155, 470, 330);
  metric(slide, ctx, 650, 160, "bodyfat", "7 итераций до критерия", C.teal);
  metric(slide, ctx, 930, 160, "a9a", "6 итераций до критерия", C.orange);
  bullet(slide, ctx, 650, 340, "Шаги принимаются через rho: сравнение фактического и модельного убывания.", C.teal);
  bullet(slide, ctx, 650, 405, "На ML-задачах отрицательная кривизна не доминировала, но trust-region контроль полезен при lambda = 0.", C.orange);
  bullet(slide, ctx, 650, 470, "Метод не нуждается в явном гессиане: используется только hess_vec.", C.blue);
  footer(slide, ctx, 8);
  return slide;
}
