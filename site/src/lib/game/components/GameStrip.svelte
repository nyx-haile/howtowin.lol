<script lang="ts">
	import { clock, goldDiffSeries } from '../replay';
	import type { GameReplay, Side } from '../types';

	/** The team's gold lead over the whole game, with a pin at each pause. */
	export let replay: GameReplay;
	export let team: Side;
	export let pins: { t: number; label: string; done: boolean }[];
	/** Hide everything after this second, so the graph can't spoil the choice. */
	export let until: number = replay.durationS;
	export let active: number | null = null;
	/** Leave out to show the pins as marks instead of buttons. */
	export let onOpen: ((i: number) => void) | null = null;

	const H = 100;
	const uid = Math.random().toString(36).slice(2, 8);
	$: series = goldDiffSeries(replay, team);
	$: end = replay.durationS;
	$: reach = Math.max(1000, ...series.map((p) => Math.abs(p.diff)));
	$: y = (diff: number) => H / 2 - (diff / reach) * (H / 2 - 6);
	$: line = series.map((p) => `${Math.min(p.t, end)},${y(p.diff)}`).join(' ');
	$: lastT = Math.min(series[series.length - 1].t, end);
	$: area = `0,${H / 2} ${line} ${lastT},${H / 2}`;
</script>

<div
	class="strip"
	style="--ours:{team === 'blue' ? '#4ea1ff' : '#ff5a5f'};--theirs:{team === 'blue'
		? '#ff5a5f'
		: '#4ea1ff'}"
>
	<svg viewBox="0 0 {end} {H}" preserveAspectRatio="none" aria-hidden="true">
		<defs>
			<clipPath id="ahead-{uid}"><rect width={Math.min(until, end)} height={H / 2} /></clipPath>
			<clipPath id="behind-{uid}">
				<rect y={H / 2} width={Math.min(until, end)} height={H / 2} />
			</clipPath>
		</defs>
		<polygon points={area} class="ours" clip-path="url(#ahead-{uid})" />
		<polygon points={area} class="theirs" clip-path="url(#behind-{uid})" />
		<line x1="0" x2={end} y1={H / 2} y2={H / 2} />
	</svg>
	{#if until < end}
		<span class="head" style="left:{(100 * until) / end}%"></span>
	{/if}
	{#each pins as pin, i (pin.t)}
		{#if onOpen}
			<button
				type="button"
				class="pin"
				class:on={i === active}
				class:done={pin.done}
				style="left:{(100 * pin.t) / end}%"
				aria-current={i === active ? 'step' : undefined}
				aria-label="{pin.label}, paused at {clock(pin.t)}{pin.done ? ', answered' : ''}"
				on:click={() => onOpen?.(i)}
			>
				<span class="mark"></span>{clock(pin.t)}
			</button>
		{:else}
			<span class="pin" style="left:{(100 * pin.t) / end}%"
				><span class="mark"></span>{clock(pin.t)}</span
			>
		{/if}
	{/each}
</div>

<style>
	.strip {
		position: relative;
		padding-bottom: 26px;
	}
	svg {
		display: block;
		width: 100%;
		height: 44px;
	}
	.ours {
		fill: color-mix(in srgb, var(--ours) 55%, transparent);
	}
	.theirs {
		fill: color-mix(in srgb, var(--theirs) 55%, transparent);
	}
	line {
		stroke: var(--text-muted);
		stroke-width: 1;
		vector-effect: non-scaling-stroke;
		opacity: 0.6;
	}
	.head {
		position: absolute;
		top: 0;
		height: 44px;
		border-left: 1px solid var(--text);
	}
	.pin {
		position: absolute;
		top: 0;
		transform: translateX(-50%);
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 2px;
		background: none;
		border: none;
		padding: 0 4px;
		font: inherit;
		font-size: 0.82rem;
		font-variant-numeric: tabular-nums;
		line-height: 1.5;
		color: var(--text-muted);
	}
	button.pin {
		cursor: pointer;
	}
	.mark {
		width: 3px;
		height: 44px;
		border-radius: 2px;
		background: var(--gold);
		opacity: 0.55;
	}
	button.pin:hover .mark,
	.pin.on .mark {
		opacity: 1;
	}
	.pin.on {
		color: var(--gold);
		font-weight: 600;
	}
	.pin.done:not(.on) {
		color: var(--text);
	}
</style>
