import { bg, C, footer, metric, title } from "../lib/common.mjs";

export async function slide02(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Данные и масштаб задач", "Плотные регрессионные и широкие классификационные наборы LIBSVM");
  const rows = [
    ["abalone", "4177 x 8", "1800 x 8", "Log-Cosh"],
    ["bodyfat", "252 x 14", "252 x 14", "Log-Cosh"],
    ["a9a", "32561 x 123", "4500 x 123", "Exponential"],
    ["gisette", "6000 x 5000", "700 x 5000", "Exponential"],
  ];
  ctx.addShape(slide, { x: 70, y: 158, w: 760, h: 356, fill: C.panel, line: ctx.line(C.grid, 1) });
  const headers = ["Датасет", "Полный размер", "В опытах", "Оракул"];
  headers.forEach((h, i) => ctx.addText(slide, {
    x: 92 + i * 180, y: 182, w: 160, h: 28,
    text: h, fontSize: 13, bold: true, color: C.teal,
  }));
  rows.forEach((r, row) => {
    const y = 232 + row * 62;
    ctx.addShape(slide, { x: 92, y: y - 8, w: 690, h: 1, fill: C.grid });
    r.forEach((cell, i) => ctx.addText(slide, {
      x: 92 + i * 180, y, w: 164, h: 30,
      text: cell, fontSize: 15, color: i === 0 ? C.text : C.muted,
      bold: i === 0,
    }));
  });
  metric(slide, ctx, 900, 168, "n = 5000", "широкий gisette: полный Ньютон не строим", C.orange);
  metric(slide, ctx, 900, 308, "lambda = 1/m", "стандартная регуляризация в базовых опытах", C.teal);
  metric(slide, ctx, 900, 448, "lambda = 0", "отдельный запуск для трека 1", C.blue);
  footer(slide, ctx, 2);
  return slide;
}
