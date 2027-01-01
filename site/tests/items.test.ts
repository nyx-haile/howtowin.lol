import { expect, test } from '@playwright/test';

test('an item choice goes from pause to comparison', async ({ page }) => {
	await page.goto('/items/sample-3');
	await page.getByRole('button', { name: /Skip to the choice/ }).click();
	const lock = page.getByRole('button', { name: /Lock it in/ });
	await expect(lock).toBeDisabled();
	await page.getByRole('button', { name: /Cut their healing/ }).click();
	await lock.click();
	await expect(page.getByRole('heading', { name: /"Cut their healing" stands out/ })).toBeVisible();
	await expect(page.getByText('Immortal Shieldbow').first()).toBeVisible();
	await expect(page.getByText('Example numbers, not results')).toBeVisible();
});
