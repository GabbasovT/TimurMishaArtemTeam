import { bg, bullet, C, footer, metric, tag, title } from "../lib/common.mjs";

export async function slide01(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  tag(slide, ctx, 64, 166, "seed = 132", C.orange);
  ctx.addText(slide, {
    x: 62, y: 210, w: 860, h: 128,
    text: "Продвинутые методы безусловной оптимизации",
    fontSize: 48,
    bold: true,
    color: C.text,
    typeface: ctx.fonts.title,
  });
  ctx.addText(slide, {
    x: 66, y: 342, w: 760, h: 52,
    text: "CG, nonlinear CG, L-BFGS, Hessian-free Newton и trust-region метод Стейхауга-Тойнта",
    fontSize: 20,
    color: C.muted,
  });
  metric(slide, ctx, 66, 470, "4", "LIBSVM датасета", C.teal);
  metric(slide, ctx, 348, 470, "11", "экспериментальных графиков", C.orange);
  metric(slide, ctx, 630, 470, "5", "отловов отрицательной кривизны", C.blue);
  bullet(slide, ctx, 950, 235, "Гессиан не строится для HFN: используется только H·v");
  bullet(slide, ctx, 950, 305, "L-BFGS хранит только пары s,y");
  bullet(slide, ctx, 950, 375, "Trust region контролирует шаг через rho и Delta");
  footer(slide, ctx, 1);
  return slide;
}
