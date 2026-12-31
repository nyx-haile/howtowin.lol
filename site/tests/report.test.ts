import { expect, test } from '@playwright/test';

test('a report states a habit, shows it on the map and suggests champions', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.goto('/report');
	await page.getByRole('link', { name: /Sample player/ }).click();
	await expect(page.getByText('These games are made up')).toBeVisible();
	await expect(page.getByRole('heading', { name: /carry a lot of gold/ })).toBeVisible();

	const moments = page.getByRole('button', { name: /^Game \d+, / });
	await expect(moments).toHaveCount(3);
	await moments.nth(1).click();
	await expect(moments.nth(1)).toHaveAttribute('aria-pressed', 'true');
	await page.getByRole('button', { name: 'Play this moment' }).click();
	await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();

	await expect(page.getByRole('heading', { name: 'Champions to try' })).toBeVisible();
	expect(errors).toEqual([]);
});

test('a report fits a phone', async ({ page }) => {
	await page.setViewportSize({ width: 360, height: 780 });
	await page.goto('/report/sample');
	await expect(page.getByRole('heading', { name: 'Champions to try' })).toBeVisible();
	const over = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(over).toBeLessThanOrEqual(0);
});
