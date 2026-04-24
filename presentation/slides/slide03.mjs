import { bg, bullet, C, footer, title } from "../lib/common.mjs";

export async function slide03(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Реализованный стек методов", "Все матричные операции в HFN проходят через matvec и hess_vec");
  const blocks = [
    ["Linear CG", "Ax=b без хранения A; 1 matvec на итерацию", C.teal],
    ["Nonlinear CG", "Polak-Ribiere + restart + Wolfe", C.orange],
    ["L-BFGS", "двухцикловая рекурсия; память O(nl)", C.blue],
    ["HFN", "внутренний CG с forcing sequence eta_k", C.teal],
    ["Steihaug-Toint", "trust-region; выход по отрицательной кривизне", C.orange],
  ];
  blocks.forEach((b, i) => {
    const x = 78 + (i % 2) * 560;
    const y = 168 + Math.floor(i / 2) * 138;
    ctx.addShape(slide, { x, y, w: 488, h: 104, fill: C.panel, line: ctx.line(C.grid, 1) });
    ctx.addShape(slide, { x, y, w: 10, h: 104, fill: b[2] });
    ctx.addText(slide, { x: x + 28, y: y + 18, w: 420, h: 30, text: b[0], fontSize: 22, bold: true, color: C.text });
    ctx.addText(slide, { x: x + 28, y: y + 54, w: 420, h: 34, text: b[1], fontSize: 14, color: C.muted });
  });
  bullet(slide, ctx, 90, 598, "ML-оракулы считают H·v как A^T(D(A v))/m + lambda v, без плотного гессиана.", C.teal);
  bullet(slide, ctx, 650, 598, "Finite-difference проверка подтвердила hess_vec на bodyfat и a9a.", C.orange);
  footer(slide, ctx, 3);
  return slide;
}
