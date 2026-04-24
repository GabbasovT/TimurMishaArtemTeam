import { bg, bullet, C, footer, metric, title } from "../lib/common.mjs";

export async function slide09(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "Итоги", "Лучший метод зависит от спектра, размерности и цены hess_vec");
  metric(slide, ctx, 74, 160, "CG", "не хранит матрицу и устойчив к kappa", C.teal);
  metric(slide, ctx, 366, 160, "L-BFGS", "лучший баланс на больших ML-задачах", C.orange);
  metric(slide, ctx, 658, 160, "HFN/ST", "меньше внешних итераций", C.blue);
  metric(slide, ctx, 950, 160, "ST", "явно обрабатывает p^T H p <= 0", C.teal);
  bullet(slide, ctx, 120, 350, "Для практических ML-задач epsilon стоит выбирать по плато test-метрики, а не по машинной точности.", C.orange);
  bullet(slide, ctx, 120, 420, "Увеличивать память L-BFGS сверх 50 пар на a9a почти бессмысленно: выигрыша мало, цена O(nl) растет.", C.teal);
  bullet(slide, ctx, 120, 490, "Trust region полезен там, где линейный поиск маскирует неопределенность гессиана и делает fallback на градиент.", C.blue);
  bullet(slide, ctx, 120, 560, "Все эксперименты воспроизводятся из scripts/run_experiments.py с seed 132.", C.orange);
  footer(slide, ctx, 9);
  return slide;
}
