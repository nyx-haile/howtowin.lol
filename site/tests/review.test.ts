import { expect, test, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';

/** What Riot's rules ask of the public walkthrough. */
const match = JSON.parse(readFileSync('../example/ex_match', 'utf8'));
const identities: string[] = [
	match.metadata.matchId,
	String(match.info.gameId),
	...match.info.participants.flatMap((p: Record<string, string>) => [
		p.puuid,
		p.summonerId,
		p.riotIdGameName,
		p.summonerName
	])
].filter((s) => s && s.length > 2);

/** Everything the browser received, and every host it asked. */
function record(page: Page) {
	const bodies: Promise<string>[] = [];
	const hosts = new Set<string>();
	page.on('response', (r) => {
		if (/javascript|json|html/.test(r.headers()['content-type'] ?? ''))
			bodies.push(r.text().catch(() => ''));
	});
	page.on('request', (r) => hosts.add(new URL(r.url()).hostname));
	return { hosts, text: async () => (await Promise.all(bodies)).join('\n') };
}

async function choose(page: Page, option: RegExp) {
	await page.getByRole('button', { name: /Skip to the choice/ }).click();
	await page.getByRole('button', { name: option }).click();
	await page.getByRole('button', { name: /Lock it in/ }).click();
}

test('a visitor can go from choosing a game to finishing a review', async ({ page }) => {
	const seen = record(page);
	await page.goto('/review');
	await expect(page.getByText('coming soon')).toHaveCount(0);
	await expect(page.getByText('These are fixed samples.')).toBeVisible();
	await page.getByRole('link', { name: /Play as Akshan/ }).click();

	await choose(page, /Get through high resistances/);
	await expect(page.getByText('Example numbers, not results')).toBeVisible();
	await expect(page.getByText('Miss Fortune has 21%')).toBeVisible();
	for (let left = 2; left > 0; left--) {
		await page.getByRole('button', { name: /^Go to your/ }).click();
		await choose(page, /Magic resist/);
	}
	await page.getByRole('button', { name: 'Finish the review' }).click();
	await expect(page.getByText('There is no score and no rank.')).toBeVisible();
	await page.getByRole('link', { name: /as Miss Fortune/ }).click();
	await expect(page.getByRole('heading', { name: 'You are Miss Fortune' })).toBeVisible();

	const text = await seen.text();
	expect(text.length).toBeGreaterThan(50_000);
	for (const id of identities) expect(text, 'a player can be identified').not.toContain(id);
	expect([...seen.hosts].filter((h) => h !== 'localhost')).toEqual(['ddragon.leagueoflegends.com']);
});

test('a visitor can stop after one choice and come back to the rest', async ({ page }) => {
	await page.goto('/review/miss-fortune');
	await choose(page, /Armor/);
	await page.getByRole('button', { name: 'Finish here' }).click();
	await expect(page.getByText('You picked "Armor".')).toBeVisible();
	await page.getByRole('button', { name: 'Try your first item' }).click();
	await expect(page.getByRole('heading', { name: 'You are Miss Fortune' })).toBeVisible();
});

test('no page dictates a move, and every page carries the Riot notice', async ({ page }) => {
	for (const path of [
		'/',
		'/review',
		'/review/akshan',
		'/review/miss-fortune',
		'/terms',
		'/privacy'
	]) {
		await page.goto(path);
		await expect(page.getByRole('contentinfo')).toContainText("isn't endorsed by Riot Games");
		await expect(page.locator('body')).not.toContainText(
			/optimal|correct (move|answer|item)|best move/i
		);
	}
});

test('invented numbers never appear without their label', async ({ page }) => {
	for (const path of ['/review', '/review/akshan', '/review/miss-fortune']) {
		await page.goto(path);
		if (path !== '/review') await choose(page, /Armor/);
		const numbers = page.getByText(/^[+−]?\d+ pts$/);
		await expect(numbers.first()).toBeVisible();
		const labelled = page.locator('.example', { hasText: 'Example numbers, not results' });
		await expect(labelled.getByText(/^[+−]?\d+ pts$/)).toHaveCount(await numbers.count());
	}
});

test('the walkthrough fits a phone', async ({ page }) => {
	await page.setViewportSize({ width: 360, height: 780 });
	const spill = () => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
	await page.goto('/review');
	expect(await spill()).toBeLessThanOrEqual(0);
	await page.goto('/review/akshan');
	await page.getByRole('button', { name: /Skip to the choice/ }).click();
	expect(await spill()).toBeLessThanOrEqual(0);
	await page.getByRole('button', { name: /Armor/ }).click();
	await page.getByRole('button', { name: /Lock it in/ }).click();
	expect(await spill()).toBeLessThanOrEqual(0);
});

test('unfinished mock lessons stay out of production, and riot.txt stays in', async ({
	request
}) => {
	expect((await request.get('/review/preview')).status()).toBe(404);
	expect((await request.get('/review/nobody')).status()).toBe(404);
	const riot = await request.get('/riot.txt');
	expect(await riot.text()).toBe(readFileSync('static/riot.txt', 'utf8'));
});

test('the privacy policy matches what the site and models do', async ({ page }) => {
	const seen = record(page);
	await page.goto('/privacy');
	const policy = page.getByRole('article');
	// The research model keeps a learned vector per account, so never claim otherwise.
	await expect(policy).toContainText('not anonymous');
	await expect(policy).not.toContainText(/anonymi[sz]ed/i);
	await expect(policy).toContainText('Cloudflare');
	// The one outside host the walkthrough contacts has to be disclosed.
	await expect(policy).toContainText("Riot Games' public image server");
	await page.goto('/review');
	expect([...seen.hosts].filter((h) => h !== 'localhost')).toEqual(['ddragon.leagueoflegends.com']);
	expect(await page.context().cookies()).toEqual([]);
});
