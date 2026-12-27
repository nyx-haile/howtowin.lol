<script lang="ts">
	import { clock, participantById, type GameState } from '../replay';
	import type { GameReplay, Side } from '../types';

	/** The spectator bar: blue on the left, red on the right, the clock between them. */
	export let replay: GameReplay;
	export let state: GameState;
	export let team: Side;

	const SIDES: Side[] = ['blue', 'red'];
	$: past = replay.events.filter((e) => e.t <= state.t);
	$: score = SIDES.map((side) => ({
		side,
		kills: past.filter((e) => e.type === 'kill' && participantById(replay, e.killer)?.team === side)
			.length,
		gold: state.champions
			.filter((c) => c.participant.team === side)
			.reduce((sum, c) => sum + c.gold, 0)
	}));
</script>

<div class="bar">
	{#each score as s, i (s.side)}
		{#if i === 1}
			<span class="clock">{clock(state.t)}</span>
		{/if}
		<span class="side {s.side}">
			<b>{s.kills}<span class="sr-only"> kills</span></b>
			<span class="facts">
				<span class="who">{s.side === team ? 'Your team' : 'Enemy team'}</span>
				<span>{(s.gold / 1000).toFixed(1)}k gold</span>
			</span>
		</span>
	{/each}
</div>

<style>
	.bar {
		display: grid;
		grid-template-columns: 1fr auto 1fr;
		align-items: center;
		gap: 14px;
		background: var(--bg-surface);
		border-radius: 10px 10px 0 0;
		padding: 8px 14px;
		font-variant-numeric: tabular-nums;
	}
	.clock {
		font-size: 1.35rem;
		font-weight: 600;
		min-width: 3.2em;
		text-align: center;
	}
	.side {
		display: flex;
		align-items: center;
		gap: 12px;
		line-height: 1.3;
	}
	.side.blue {
		flex-direction: row-reverse;
		text-align: right;
		--c: #4ea1ff;
	}
	.side.red {
		--c: #ff5a5f;
	}
	b {
		font-size: 1.35rem;
		color: var(--c);
	}
	.facts {
		display: flex;
		flex-direction: column;
		font-size: 0.78rem;
		color: var(--text-muted);
		white-space: nowrap;
	}
	.who {
		color: var(--text);
	}
	.sr-only {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0, 0, 0, 0);
	}
</style>
