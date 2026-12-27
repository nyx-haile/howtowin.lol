<script lang="ts">
	import WaitlistForm from '$lib/WaitlistForm.svelte';
</script>

<svelte:head>
	<title>howtowin.lol — Duolingo for League of Legends</title>
	<meta
		name="description"
		content="Post-game coaching for League of Legends. Replay a finished game, stop before each item, and decide what it should do."
	/>
</svelte:head>

<div class="landing">
	<header class="hero">
		<h1>howtowin<span class="dot">.lol</span></h1>
		<p class="tag">Duolingo for League of Legends.</p>
		<p class="lede">
			Replay a finished game and stop just before each item you completed. Say what that item should
			do, then watch what happened next.
		</p>

		<WaitlistForm source="landing" marginBottom="0" />
		<a class="secondary" href="/review">Try a sample review</a>
	</header>

	<section class="pillars">
		<div class="pillar">
			<h3>Not another stats site</h3>
			<p>
				We don't show you KDA. We show you the <em>decisions</em>, on the map you played, with the
				enemies' items and resists in front of you.
			</p>
		</div>
		<div class="pillar">
			<h3>Reasons, not a build order</h3>
			<p>
				Each question is about what an item should do, like cutting healing or adding armor. Several
				items can do the same job, so the build stays yours.
			</p>
		</div>
		<div class="pillar">
			<h3>Progression, not doom-scroll</h3>
			<p>
				Coming next: the choices that keep tripping you up come back as practice. No leaderboards,
				no toxicity.
			</p>
		</div>
	</section>

	<section class="status">
		<h3>Where we are</h3>
		<p>
			We're in closed development, waiting for production API access from Riot Games. Until then you
			can <a href="/review">play through a sample game</a>. Leave your email above and we'll write
			when you can review your own.
		</p>
	</section>
</div>

<style>
	.landing {
		max-width: 780px;
		margin: 0 auto;
		display: flex;
		flex-direction: column;
		gap: 56px;
	}
	.hero {
		display: flex;
		flex-direction: column;
		gap: 16px;
		align-items: flex-start;
		padding-top: 24px;
	}
	h1 {
		font-size: 2.8rem;
		font-weight: 800;
		letter-spacing: -0.04em;
	}
	.dot {
		color: var(--accent);
	}
	.tag {
		font-size: 1.15rem;
		color: var(--text);
		font-weight: 600;
	}
	.lede {
		color: var(--text-muted);
		line-height: 1.65;
		max-width: 580px;
		font-size: 1rem;
	}
	.secondary {
		background: transparent;
		color: var(--text-muted);
		border: 1px solid var(--border);
		padding: 10px 16px;
		border-radius: 8px;
		cursor: pointer;
		font-size: 0.95rem;
	}
	.secondary:hover {
		color: var(--text);
		border-color: var(--accent);
	}
	.pillars {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
		gap: 20px;
	}
	.pillar {
		background: var(--bg-surface);
		border: 1px solid var(--border);
		border-radius: 10px;
		padding: 20px;
	}
	.pillar h3 {
		font-size: 1rem;
		margin-bottom: 10px;
	}
	.pillar p {
		color: var(--text-muted);
		font-size: 0.9rem;
		line-height: 1.6;
	}
	.status h3 {
		font-size: 1rem;
		margin-bottom: 10px;
	}
	.status p {
		color: var(--text-muted);
		line-height: 1.65;
	}
</style>
