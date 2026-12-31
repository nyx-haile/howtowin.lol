<svelte:head>
	<title>Privacy Policy — howtowin.lol</title>
	<meta name="description" content="Privacy Policy for howtowin.lol." />
</svelte:head>

<article class="legal-page">
	<h1>Privacy Policy</h1>
	<p class="meta">Last updated: 2026-12-31</p>

	<section>
		<h2>1. Scope</h2>
		<p>
			This policy covers two groups of people: visitors to howtowin.lol, and League of Legends
			players whose ranked games we use to train our models, who may never have visited. The site is
			in closed development. You can play sample reviews and join a waitlist, but you can't look up
			an account yet.
		</p>
	</section>

	<section>
		<h2>2. If you visit the site</h2>
		<ul>
			<li>
				<strong>Waitlist (optional):</strong> if you join, we store your email address, the page you
				joined from, when you first and last submitted the form, and how many times. We use it only to
				send launch updates, and keep it until you ask us to remove it.
			</li>
			<li>
				<strong>Hosting:</strong> Cloudflare serves the site and stores the waitlist. Like any host,
				it processes your IP address and browser details to deliver pages and block abuse. We don't keep
				a separate visitor log.
			</li>
			<li>
				<strong>Game pictures:</strong> champion, item and map pictures load from Riot Games' public
				image server, so Riot receives your IP address and browser details when a page shows them.
			</li>
			<li>
				<strong>Your browser's storage:</strong> some practice pages save your progress, and what you
				typed as your plan, in your own browser. It isn't sent to us, and clearing your browser's site
				data removes it.
			</li>
		</ul>
		<p>
			We don't use advertising, analytics or tracking cookies. We never ask for your Riot password.
		</p>
	</section>

	<section>
		<h2>3. If you played in a game we train on</h2>
		<p>
			We collect ranked games through the Riot Games API to learn which decisions change the chance
			of winning. For each player this includes the account ID Riot gives us (<code>puuid</code>),
			and can include Riot ID and rank, along with what happened in the game: champion, items, gold,
			positions, kills and the result.
		</p>
		<p>
			This data is <strong>not anonymous</strong>. Games stay linked to account IDs, and one of our
			research models learns a separate set of numbers for each account so it can tell players
			apart. Sample games on this site are shown without player names or account IDs.
		</p>
	</section>

	<section>
		<h2>4. When you can review your own games</h2>
		<p>
			That feature isn't open. It will need your Riot ID to find your account and fetch your match
			history from the Riot Games API. We'll update this policy before it opens to say what is kept
			and for how long.
		</p>
	</section>

	<section>
		<h2>5. Who we share data with</h2>
		<p>
			We don't sell personal data. We use service providers to run the site and our models,
			including Cloudflare for hosting and the waitlist, and an email service when we send launch
			updates. We may disclose data if the law requires it. Data from the Riot Games API is also
			covered by the
			<a
				href="https://developer.riotgames.com/policies/general"
				target="_blank"
				rel="noopener noreferrer">Riot developer policies</a
			>.
		</p>
	</section>

	<section>
		<h2>6. Your choices</h2>
		<p>
			Email <a href="mailto:privacy@howtowin.lol">privacy@howtowin.lol</a> to see, correct or delete
			what we hold about your email address or Riot account. You can ask this wherever you live. If GDPR
			or CCPA covers you, you may have further rights, including a copy of your data in a portable format.
		</p>
		<p>
			If you ask us to delete your Riot account's data, we remove it from the games we train on. A
			model trained before that keeps what it learned until it is retrained or retired.
		</p>
	</section>

	<section>
		<h2>7. Children</h2>
		<p>
			The site is not directed at children under 13, and we do not knowingly collect data from them.
			If you believe we have, please contact us and we will delete it.
		</p>
	</section>

	<section>
		<h2>8. Changes and contact</h2>
		<p>
			We'll post changes on this page with a new date. Questions:
			<a href="mailto:privacy@howtowin.lol">privacy@howtowin.lol</a>.
		</p>
	</section>
</article>

<style>
	.legal-page {
		max-width: 720px;
		display: flex;
		flex-direction: column;
		gap: 24px;
	}
	h1 {
		font-size: 1.8rem;
		margin-bottom: 4px;
	}
	.meta {
		color: var(--text-muted);
		font-size: 0.85rem;
		margin-top: -16px;
	}
	h2 {
		font-size: 1.05rem;
		margin-bottom: 8px;
	}
	p,
	li {
		color: var(--text-muted);
		line-height: 1.65;
		font-size: 0.95rem;
	}
	ul {
		padding-left: 20px;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	p + p,
	ul + p {
		margin-top: 12px;
	}
	code {
		background: var(--bg-hover);
		padding: 1px 6px;
		border-radius: 3px;
		font-size: 0.85rem;
		color: var(--text);
	}
	strong {
		color: var(--text);
	}
</style>
