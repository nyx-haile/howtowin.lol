<script lang="ts">
	import WaitlistForm from '$lib/WaitlistForm.svelte';
	import ItemReviewStage from '$lib/game/components/ItemReviewStage.svelte';
	import { samples } from '$lib/game/walkthrough';
	import type { PageData } from './$types';

	export let data: PageData;
	$: ({ sample } = data);
	$: replay = sample.review.replay;
	$: won = replay.winner === sample.review.team;
	$: patch = replay.patch.split('.').slice(0, 2).join('.');
	$: others = samples.filter((s) => s.slug !== sample.slug);
</script>

<svelte:head>
	<title>{sample.name} sample review — howtowin.lol</title>
	<meta
		name="description"
		content="Play through a sample League of Legends review: the replay stops before each item and asks what it should do."
	/>
</svelte:head>

<div class="page">
	<header>
		<a class="back" href="/review">← sample games</a>
		<h1>
			{sample.name}, {sample.role.toLowerCase()}
			<span class="result" class:won>{won ? 'Victory' : 'Defeat'}</span>
		</h1>
		<p class="sample">
			<b>Sample game.</b> A real ranked game from patch {patch}, shown without player names.
			Comparison numbers are made up.
		</p>
	</header>

	{#key sample.slug}
		<ItemReviewStage review={sample.review}>
			<div slot="after" class="after">
				{#each others as o (o.slug)}
					<a class="primary" href="/review/{o.slug}">Play the same game as {o.name}</a>
				{/each}
				<div class="wait">
					<h3>Want this for your own games?</h3>
					<p>
						We're waiting for production API access from Riot Games. Leave your email and we'll
						write when it opens.
					</p>
					<WaitlistForm source="review" maxWidth="520px" />
				</div>
			</div>
		</ItemReviewStage>
	{/key}
</div>

<style>
	.page {
		max-width: 1160px;
		display: flex;
		flex-direction: column;
		gap: 16px;
	}
	header {
		display: grid;
		grid-template-columns: auto 1fr;
		column-gap: 24px;
		row-gap: 4px;
		align-items: baseline;
	}
	.back {
		grid-column: 1 / -1;
		color: var(--text-muted);
		font-size: 0.9rem;
	}
	h1 {
		font-size: 1.5rem;
		line-height: 1.3;
	}
	.result {
		color: var(--loss);
		font-size: 0.9rem;
		font-weight: 500;
		margin-left: 6px;
	}
	.result.won {
		color: var(--win);
	}
	.sample {
		color: var(--text-muted);
		font-size: 0.88rem;
		line-height: 1.5;
	}
	.sample b {
		color: var(--gold);
		font-weight: 600;
	}
	@media (max-width: 760px) {
		header {
			grid-template-columns: 1fr;
		}
	}
	.after {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 24px;
	}
	.primary {
		background: var(--accent);
		color: white;
		border-radius: 6px;
		padding: 10px 16px;
	}
	.wait {
		display: flex;
		flex-direction: column;
		gap: 10px;
		border-top: 1px solid var(--border);
		padding-top: 20px;
		width: 100%;
	}
	.wait h3 {
		font-size: 1rem;
	}
	.wait p {
		color: var(--text-muted);
	}
</style>
