<script lang="ts">
	import { onMount } from 'svelte';
	import { championName, initials, portraitUrl } from '../champions';
	import type { Side } from '../types';

	export let champion: string;
	export let patch: string;
	export let team: Side;
	export let size = 32;

	// Shown only once loaded, so a blocked image leaves the initials.
	let loaded = false;
	onMount(() => {
		const img = new Image();
		img.onload = () => (loaded = true);
		img.src = portraitUrl(champion, patch);
	});
</script>

<span class="portrait {team}" style="--size:{size}px" title={championName(champion)}>
	{#if loaded}
		<img
			src={portraitUrl(champion, patch)}
			alt={championName(champion)}
			width={size}
			height={size}
		/>
	{:else}
		<span aria-label={championName(champion)} role="img">{initials(champion)}</span>
	{/if}
</span>

<style>
	.portrait {
		width: var(--size);
		height: var(--size);
		border-radius: 50%;
		border: 2px solid var(--c);
		overflow: hidden;
		display: inline-grid;
		place-items: center;
		flex-shrink: 0;
		background: #1d2430;
		font-size: calc(var(--size) * 0.36);
		font-weight: 700;
	}
	.blue {
		--c: #4ea1ff;
	}
	.red {
		--c: #ff5a5f;
	}
	img {
		width: 112%;
		height: 112%;
		display: block;
	}
</style>
