<script lang="ts">
	import { tierName, type PlayerReport } from '../report';

	/** Average CS by minute, and the stretch where the gap opens fastest. */
	export let curve: NonNullable<PlayerReport['curve']>;
	export let tier: string;
	export let minutes = 25;

	const H = 230;
	const PAD = { top: 12, right: 92, bottom: 24, left: 36 };
	let width = 640;
	let at: number | null = null;

	$: n = Math.min(curve.you.length, curve.peers.length, minutes);
	$: gap = Array.from({ length: n }, (_, i) => curve.you[i] - curve.peers[i]);
	$: top = Math.ceil(Math.max(curve.you[n - 1], curve.peers[n - 1]) / 50) * 50;
	$: x = (m: number) => PAD.left + ((m - 1) / (n - 1)) * (width - PAD.left - PAD.right);
	$: y = (v: number) => PAD.top + (1 - v / top) * (H - PAD.top - PAD.bottom);
	$: path = (v: number[]) =>
		v
			.slice(0, n)
			.map((c, i) => `${i ? 'L' : 'M'}${x(i + 1).toFixed(1)},${y(c).toFixed(1)}`)
			.join('');
	$: worst = worstStretch(gap);
	// Names at the line ends, kept apart when the lines finish close together.
	$: ends = spread(y(curve.you[n - 1]), y(curve.peers[n - 1]));

	function worstStretch(g: number[]): { from: number; to: number; lost: number } | null {
		let best = { from: 0, to: 0, lost: 0 };
		for (let i = 1; i + 4 < g.length; i++) {
			const lost = g[i] - g[i + 4];
			if (lost > best.lost) best = { from: i + 1, to: i + 5, lost };
		}
		return best.lost >= 2 ? best : null;
	}
	function spread(a: number, b: number): [number, number] {
		const need = 18 - Math.abs(a - b);
		if (need <= 0) return [a, b];
		return a <= b ? [a - need / 2, b + need / 2] : [a + need / 2, b - need / 2];
	}
	function move(e: PointerEvent) {
		const box = (e.currentTarget as SVGElement).getBoundingClientRect();
		const m = Math.round(
			((e.clientX - box.left - PAD.left) / (width - PAD.left - PAD.right)) * (n - 1) + 1
		);
		at = m >= 1 && m <= n ? m : null;
	}
</script>

<figure bind:clientWidth={width}>
	<figcaption>
		{#if worst}
			Your average CS. The gap grows fastest from {worst.from}:00 to {worst.to}:00, where you lose {Math.round(
				worst.lost
			)} CS to your rank.
		{:else}
			Your average CS by minute.
		{/if}
	</figcaption>
	<svg
		{width}
		height={H}
		role="img"
		aria-label="Average CS by minute. At minute {n}, you have {Math.round(
			curve.you[n - 1]
		)} and {tierName(tier)} has {Math.round(curve.peers[n - 1])}."
		on:pointermove={move}
		on:pointerleave={() => (at = null)}
	>
		{#each [0, top / 2, top] as t (t)}
			<line x1={PAD.left} x2={width - PAD.right} y1={y(t)} y2={y(t)} class="grid" />
			<text x={PAD.left - 8} y={y(t) + 4} class="axis end">{t}</text>
		{/each}
		{#each Array.from({ length: Math.floor(n / 5) }, (_, i) => (i + 1) * 5) as m (m)}
			<text x={x(m)} y={H - 6} class="axis mid">{m}:00</text>
		{/each}
		{#if worst}
			<rect
				x={x(worst.from)}
				y={PAD.top}
				width={x(worst.to) - x(worst.from)}
				height={H - PAD.top - PAD.bottom}
				class="worst"
			/>
		{/if}
		<path d={path(curve.peers)} class="peers" />
		<path d={path(curve.you)} class="you" />
		<text x={x(n) + 8} y={ends[0] + 4} class="name">You {Math.round(curve.you[n - 1])}</text>
		<text x={x(n) + 8} y={ends[1] + 4} class="name dim"
			>{`${tierName(tier)} `}{Math.round(curve.peers[n - 1])}</text
		>
		{#if at}
			<line x1={x(at)} x2={x(at)} y1={PAD.top} y2={H - PAD.bottom} class="cross" />
			<circle cx={x(at)} cy={y(curve.peers[at - 1])} r="4" class="p" />
			<circle cx={x(at)} cy={y(curve.you[at - 1])} r="4" class="y" />
		{/if}
	</svg>
	<p>
		{#if at}
			{at}:00: you have {Math.round(curve.you[at - 1])} CS, {tierName(tier)} players on your champions
			{Math.round(curve.peers[at - 1])}.
		{/if}
	</p>
</figure>

<style>
	figcaption {
		font-size: 0.95rem;
		margin-bottom: 6px;
	}
	svg {
		display: block;
		touch-action: pan-y;
	}
	.grid {
		stroke: #20202e;
	}
	.axis {
		fill: #9a9aa8;
		font-size: 12px;
	}
	.end {
		text-anchor: end;
	}
	.mid {
		text-anchor: middle;
	}
	.worst {
		fill: #d98a0b;
		opacity: 0.13;
	}
	path {
		fill: none;
		stroke-width: 2;
		stroke-linejoin: round;
	}
	.peers {
		stroke: #b4b4c4;
	}
	.you {
		stroke: #d98a0b;
	}
	.name {
		fill: var(--text);
		font-size: 13px;
	}
	.dim {
		fill: #b4b4c4;
	}
	.cross {
		stroke: #4a4a5c;
	}
	.p {
		fill: #b4b4c4;
	}
	.y {
		fill: #d98a0b;
	}
	p {
		min-height: 1.6em;
		font-size: 0.9rem;
		color: #a5a5b4;
	}
</style>
