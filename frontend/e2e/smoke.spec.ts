/**
 * Browser smoke test: every page renders real rows from the API with no console errors.
 * Runs against a server on BASE_URL (CI: uvicorn serving synthetic demo artifacts + dist/).
 */
import { expect, test, type Page } from "@playwright/test";

function trackErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

test("board lists prospects and opens a prospect", async ({ page }) => {
  const errors = trackErrors(page);
  await page.goto("/board");
  const rows = page.locator("tbody tr");
  await expect(rows.first()).toBeVisible();
  expect(await rows.count()).toBeGreaterThan(5);
  await rows.first().locator("a").first().click();
  await expect(page.getByText("Qué jugador NBA puede llegar a ser")).toBeVisible();
  expect(errors).toEqual([]);
});

test("team page shows needs and a full recommendations table", async ({ page }) => {
  const errors = trackErrors(page);
  await page.goto("/teams");
  await expect(page.getByText("Carencias de la rotación actual")).toBeVisible();
  const recs = page.locator("table").first().locator("tbody tr");
  await expect(recs.first()).toBeVisible();
  // The table must not be clipped by the layout (regression: cards shrinking in a flex column).
  const box = await page.locator("table").first().boundingBox();
  expect(box?.height ?? 0).toBeGreaterThan(200);
  expect(errors).toEqual([]);
});

test("mock draft has 30 picks and keeps settings in the URL", async ({ page }) => {
  const errors = trackErrors(page);
  await page.goto("/mock?rounds=1&strategy=model");
  await expect(page.locator("tbody tr")).toHaveCount(30);
  await expect(page).toHaveURL(/strategy=model/);
  expect(errors).toEqual([]);
});

test("compare and model pages render", async ({ page, request }) => {
  const errors = trackErrors(page);
  const board = await (await request.get("/api/prospects?limit=2")).json();
  const [a, b] = board.rows.map((r: { athlete_id: number }) => r.athlete_id);
  await page.goto(`/compare?a=${a}&b=${b}`);
  await expect(page.getByText("Ranking talento")).toBeVisible();
  await page.goto("/model");
  await expect(page.getByText("Cómo funciona y cuánto acierta")).toBeVisible();
  expect(errors).toEqual([]);
});
