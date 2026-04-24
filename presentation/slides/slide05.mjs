import { bg, bullet, C, footer, image, title } from "../lib/common.mjs";

const ROOT = "/Users/timur/Downloads/optimization methods/TimurMishaArtemTeam";

export async function slide05(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Сравнение методов на ML-оракулах", "На широких данных L-BFGS и trust region сохраняют лучшую стоимость итерации");
  await image(slide, ctx, `${ROOT}/artifacts/figures/methods_a9a.png`, 58, 150, 560, 310);
  await image(slide, ctx, `${ROOT}/artifacts/figures/methods_gisette.png`, 652, 150, 560, 310);
  bullet(slide, ctx, 82, 500, "a9a: HFN/ST делают около 6 внешних итераций, L-BFGS - 32, но все быстро сходятся.", C.teal);
  bullet(slide, ctx, 82, 558, "gisette: GD и NCG заметно дольше; L-BFGS и ST выигрывают по времени.", C.orange);
  bullet(slide, ctx, 700, 500, "Полный Ньютон не строился для n=5000: плотный гессиан здесь непрактичен.", C.blue);
  bullet(slide, ctx, 700, 558, "HFN выигрывает по числу итераций, но платит внутренними hess_vec.", C.teal);
  footer(slide, ctx, 5);
  return slide;
}
