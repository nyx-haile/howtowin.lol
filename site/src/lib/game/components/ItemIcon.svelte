<script lang="ts">
	import { itemIconUrl } from '../itemReview';

	export let item: { id: number; name: string };
	export let patch: string;
	export let size = 28;
	/** Name the item for screen readers and on hover, when no text beside it does. */
	export let named = false;
	let failed = false;
</script>

{#if failed}
	<span
		class="icon text"
		style="--size:{size}px"
		title={named ? item.name : undefined}
		aria-hidden={!named}>{item.name.slice(0, 2)}</span
	>
{:else}
	<img
		class="icon"
		src={itemIconUrl(item.id, patch)}
		style="--size:{size}px"
		alt={named ? item.name : ''}
		title={named ? item.name : undefined}
		width={size}
		height={size}
		on:error={() => (failed = true)}
	/>
{/if}

<style>
	.icon {
		width: var(--size);
		height: var(--size);
		border-radius: 4px;
		border: 1px solid var(--border);
		flex-shrink: 0;
	}
	.text {
		display: inline-grid;
		place-items: center;
		font-size: 0.7rem;
		color: var(--text-muted);
	}
</style>
