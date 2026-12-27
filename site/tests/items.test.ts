import { expect, test } from '@playwright/test';

test('an item choice goes from pause to comparison', async ({ page }) => {
	await page.goto('/items/NA1_5081314144-3');
	await page.getByRole('button', { name: /Skip to the choice/ }).click();
	const lock = page.getByRole('button', { name: /Lock it in/ });
	await expect(lock).toBeDisabled();
	await page.getByRole('button', { name: /Cut their healing/ }).click();
	await lock.click();
	await expect(page.getByText('has gone clearly better from here')).toBeVisible();
	await expect(page.getByText('Immortal Shieldbow')).toBeVisible();
	await expect(page.getByText('made-up numbers')).toBeVisible();
});
