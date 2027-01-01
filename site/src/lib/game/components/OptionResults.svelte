<script lang="ts">
	import {
		clue,
		points,
		signed,
		type ItemJob,
		type ItemMoment,
		type ItemReview
	} from '../itemReview';
	import ItemIcon from './ItemIcon.svelte';

	/** Every option after the choice: the recorded fact behind it, then how it compared. */
	export let review: ItemReview;
	export let moment: ItemMoment;
	export let picked: ItemJob | null = null;

	$: rated = moment.verdict === 'clear' || moment.verdict === 'close';
	$: pts = (z: number) => points(moment.situation.ahead, z);
	$: reach = Math.max(
		10,
		...moment.options.flatMap((o) =>
			o.effect ? [Math.abs(pts(o.effect.low)), Math.abs(pts(o.effect.high))] : []
		)
	);
	$: at = (z: number) => 50 + (50 * pts(z)) / reach;
</script>

<div class="results" class:example={rated && review.illustrative}>
	{#if rated}
		<div class="head">
			{#if review.illustrative}
				<strong>Example numbers, not results</strong>
			{/if}
			<span>
				Win chance {review.playForwardS / 60} minutes later, compared with what you bought
			</span>
		</div>
	{/if}
	<ul>
		{#each moment.options as o (o.job)}
			{@const fact = clue(review, moment, o.job)}
			<li>
				<span class="label">
					{o.label}
					{#if o.job === picked}<em>your pick</em>{/if}
					{#if o.job === moment.job}<em class="bought">bought</em>{/if}
				</span>
				{#if rated}
					<span class="axis">
						{#if o.effect && o.job !== moment.job}
							<span
								class="range"
								style="left:{at(o.effect.low)}%;width:{at(o.effect.high) - at(o.effect.low)}%"
							></span>
							<span class="dot" style="left:{at(o.effect.effect)}%"></span>
						{/if}
					</span>
					<span class="n">
						{o.effect && o.job !== moment.job ? `${signed(pts(o.effect.effect))} pts` : ''}
					</span>
				{/if}
				<span class="fact">
					<span class="icons">
						{#each o.items as item (item.id)}
							<ItemIcon {item} patch={review.replay.patch} size={20} named />
						{/each}
					</span>
					{fact ?? ''}
				</span>
			</li>
		{/each}
	</ul>
</div>

<style>
	.results {
		display: flex;
		flex-direction: column;
		gap: 10px;
	}
	/* Hatching marks invented numbers, so a cropped screenshot still says so. */
	.example {
		border: 1px dashed color-mix(in srgb, var(--gold) 65%, transparent);
		border-radius: 8px;
		padding: 12px 14px;
		background: repeating-linear-gradient(
			-45deg,
			transparent 0 9px,
			color-mix(in srgb, var(--gold) 7%, transparent) 9px 11px
		);
	}
	.head {
		display: flex;
		flex-direction: column;
		font-size: 0.85rem;
		color: var(--text-muted);
	}
	.head strong {
		color: var(--gold);
		font-weight: 600;
	}
	ul {
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 9px;
	}
	li {
		display: grid;
		grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr) 4em;
		column-gap: 10px;
		row-gap: 2px;
		align-items: center;
		font-size: 0.92rem;
	}
	em {
		font-style: normal;
		font-size: 0.75rem;
		color: var(--text);
		background: color-mix(in srgb, var(--accent) 45%, transparent);
		border-radius: 4px;
		padding: 1px 6px;
		margin-left: 4px;
		white-space: nowrap;
	}
	em.bought {
		background: var(--border);
	}
	.axis {
		position: relative;
		height: 16px;
		background: linear-gradient(var(--text-muted), var(--text-muted)) center / 1px 100% no-repeat;
	}
	.range {
		position: absolute;
		top: 6px;
		height: 4px;
		border-radius: 2px;
		background: color-mix(in srgb, var(--accent) 65%, transparent);
	}
	.dot {
		position: absolute;
		top: 3px;
		width: 10px;
		height: 10px;
		margin-left: -5px;
		border-radius: 50%;
		background: #a5a7ff;
	}
	.n {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.fact {
		grid-column: 1 / -1;
		display: flex;
		align-items: center;
		gap: 8px;
		color: var(--text-muted);
		font-size: 0.82rem;
		line-height: 1.4;
	}
	.icons {
		display: inline-flex;
		gap: 2px;
	}
</style>
