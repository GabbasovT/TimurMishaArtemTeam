import { bg, bullet, C, footer, image, title } from "../lib/common.mjs";

const ROOT = "/Users/timur/Downloads/optimization methods/TimurMishaArtemTeam";

export async function slide07(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Трек 1: отрицательная кривизна", "Стейхауг-Тойнт превращает p^T H p <= 0 в граничный trust-region шаг");
  await image(slide, ctx, `${ROOT}/artifacts/figures/track_trajectory.png`, 60, 145, 560, 430);
  await image(slide, ctx, `${ROOT}/artifacts/figures/track_radius.png`, 670, 145, 500, 300);
  bullet(slide, ctx, 690, 482, "Внутренний цикл 5 раз завершался по отрицательной кривизне.", C.orange);
  bullet(slide, ctx, 690, 540, "Радиус Delta балансирует между осторожным и ньютоновским режимами.", C.teal);
  bullet(slide, ctx, 690, 598, "Шаг принимается только при положительном фактическом убывании.", C.blue);
  footer(slide, ctx, 7);
  return slide;
}
