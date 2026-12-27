<script lang="ts">
	import { itemReviews, reviewId } from '$lib/game/itemReview';
	import { championName } from '$lib/game/champions';
	import { clock, participantById } from '$lib/game/replay';
</script>

<svelte:head>
	<title>Item choices — howtowin.lol</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<section>
	<h2>Item choices</h2>
	<p class="sub">Pick a game. It pauses each time you were about to finish an item.</p>
	<ul>
		{#each itemReviews as r (reviewId(r))}
			{@const me = participantById(r.replay, r.playerId)}
			<li>
				<a href="/items/{reviewId(r)}">
					<strong>{me ? championName(me.champion) : ''}</strong>
					<span class:won={r.replay.winner === r.team} class="result">
						{r.replay.winner === r.team ? 'win' : 'loss'}
					</span>
					<span class="sub">
						{r.moments.map((m) => clock(m.t)).join(', ')}
						{#if r.illustrative}· sample{/if}
					</span>
				</a>
			</li>
		{/each}
	</ul>
</section>

<style>
	section {
		max-width: 680px;
		display: flex;
		flex-direction: column;
		gap: 14px;
	}
	.sub {
		color: var(--text-muted);
		font-size: 0.9rem;
	}
	ul {
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	a {
		display: flex;
		gap: 12px;
		align-items: baseline;
		padding: 14px 16px;
		border: 1px solid var(--border);
		border-radius: 8px;
		color: var(--text);
	}
	a:hover {
		background: var(--bg-hover);
	}
	.result {
		color: var(--loss);
		font-size: 0.85rem;
	}
	.result.won {
		color: var(--win);
	}
</style>
