import { bg, C, footer, image, metric, title } from "../lib/common.mjs";

const ROOT = "/Users/timur/Downloads/optimization methods/TimurMishaArtemTeam";

export async function slide04(presentation, ctx) {
  const slide = presentation.slides.add();
  bg(slide, ctx);
  title(slide, ctx, "CG и L-BFGS: где появляется выигрыш", "CG меньше страдает от kappa, L-BFGS быстро выходит на плато по памяти");
  await image(slide, ctx, `${ROOT}/artifacts/figures/cg_conditioning.png`, 62, 150, 560, 360);
  await image(slide, ctx, `${ROOT}/artifacts/figures/lbfgs_memory_time.png`, 670, 150, 500, 320);
  metric(slide, ctx, 690, 500, "l = 10..50", "зона практического плато на a9a", C.teal);
  metric(slide, ctx, 960, 500, "l = 0", "эквивалент GD с Wolfe; заметно медленнее", C.orange);
  footer(slide, ctx, 4);
  return slide;
}
