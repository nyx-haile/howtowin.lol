<script lang="ts">
	import { itemIconUrl } from '../itemReview';

	export let item: { id: number; name: string };
	export let patch: string;
	let failed = false;
</script>

{#if failed}
	<span class="icon text" aria-hidden="true">{item.name.slice(0, 2)}</span>
{:else}
	<img
		class="icon"
		src={itemIconUrl(item.id, patch)}
		alt=""
		width="28"
		height="28"
		on:error={() => (failed = true)}
	/>
{/if}

<style>
	.icon {
		width: 28px;
		height: 28px;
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
