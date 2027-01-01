<script lang="ts">
	import ItemReviewStage from '$lib/game/components/ItemReviewStage.svelte';
	import { reviewId } from '$lib/game/itemReview';
	import type { PageData } from './$types';

	export let data: PageData;
	$: ({ review } = data);
	$: patch = review.replay.patch.split('.').slice(0, 2).join('.');
</script>

<svelte:head>
	<title>Item choices — howtowin.lol</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<div class="page">
	<a class="muted" href="/items">← games</a>
	{#key reviewId(review)}
		<ItemReviewStage {review} />
	{/key}
	{#if review.illustrative}
		<p class="muted foot">
			Sample. The game is real (patch {patch}). The comparison numbers are made up to show how a
			rated choice will look.
		</p>
	{/if}
</div>

<style>
	.page {
		max-width: 1160px;
		display: flex;
		flex-direction: column;
		gap: 16px;
	}
	.muted {
		color: var(--text-muted);
	}
	.foot {
		border-top: 1px solid var(--border);
		padding-top: 12px;
		font-size: 0.85rem;
	}
</style>
