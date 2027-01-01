<script lang="ts">
	import { onDestroy } from 'svelte';
	import EventFeed from '$lib/game/components/EventFeed.svelte';
	import Minimap from '$lib/game/components/Minimap.svelte';
	import { championName } from '$lib/game/champions';
	import { clock, stateAt } from '$lib/game/replay';
	import type { GameReplay } from '$lib/game/types';
	import type { GameRow, Moment } from '../report';

	/** The minutes in the player's own games where a habit showed. */
	export let moments: Moment[];
	export let games: GameRow[];
	export let replays: Record<string, GameReplay>;

	const SPEED = 12; // game seconds per real second
	let index = 0;
	let now = pauseAt(moments[0]);
	let playing = false;
	let raf = 0;
	let last = 0;

	$: moment = moments[index];
	$: replay = replays[moment.game];
	$: game = games[moment.game];
	$: start = Math.max(0, moment.t - 30);
	$: end = Math.min(replay.durationS, Math.max(moment.until ?? 0, moment.t + 90));
	$: view = stateAt(replay, now);
	$: played = replay.events.filter((e) => e.t > start && e.t <= now);
	$: percent = (n: number) => `${Math.round(n * 100)}%`;

	/** Just before a death, while the player is still standing; else the moment itself. */
	function pauseAt(m: Moment): number {
		const seat = games[m.game].seat;
		const died = replays[m.game].events.some(
			(e) => e.type === 'kill' && e.victim === seat && Math.abs(e.t - m.t) <= 1
		);
		return died ? m.t - 4 : m.t;
	}
	function text(s: string): string {
		return s.replace(/\{(\w+)\}/g, (_, key) => championName(key));
	}
	function choose(i: number) {
		stop();
		index = i;
		now = pauseAt(moments[i]);
	}
	function stop() {
		playing = false;
		if (raf) cancelAnimationFrame(raf);
	}
	function toggle() {
		if (playing) return stop();
		if (now >= end || now === pauseAt(moment)) now = start;
		playing = true;
		last = 0;
		raf = requestAnimationFrame(frame);
	}
	function frame(ts: number) {
		if (!playing) return;
		now = Math.min(end, now + (last ? (ts - last) / 1000 : 0) * SPEED);
		last = ts;
		if (now >= end) return stop();
		raf = requestAnimationFrame(frame);
	}
	onDestroy(() => {
		if (raf) stop();
	});
</script>

<div class="player">
	<div class="map">
		<Minimap
			{replay}
			state={view}
			team={game.side}
			you={game.seat}
			art
			marks={played.filter((e) => e.type !== 'building')}
		/>
	</div>
	<ol class="list">
		{#each moments as m, i (m.game)}
			<li>
				<button class="moment" aria-pressed={i === index} on:click={() => choose(i)}>
					<span class="when">
						Game {m.game + 1}, {clock(m.t)}
						<span>
							{championName(games[m.game].champion)} against {championName(games[m.game].rival)},
							{games[m.game].won ? 'win' : 'loss'}
						</span>
					</span>
					{text(m.text)}
					{#if m.swing}
						<span class="swing">
							Your team's estimated chance of winning went from {percent(m.swing[1])} at {clock(
								m.swing[0]
							)} to {percent(m.swing[3])} at {clock(m.swing[2])}.
						</span>
					{/if}
				</button>
			</li>
		{/each}
	</ol>
	<div class="side">
		<div class="controls">
			<button class="play" on:click={toggle}>{playing ? 'Pause' : 'Play this moment'}</button>
			<input
				type="range"
				min={start}
				max={end}
				step="1"
				bind:value={now}
				on:input={stop}
				aria-label="Time in the game"
				aria-valuetext={clock(now)}
			/>
			<span class="clock">{clock(now)}</span>
		</div>
		<div class="feed"><EventFeed {replay} events={played} limit={4} /></div>
	</div>
</div>

<style>
	.player {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		grid-template-areas: 'map list' 'map side';
		grid-template-rows: auto 1fr;
		gap: 14px 24px;
		align-items: start;
	}
	.map {
		grid-area: map;
	}
	.list {
		grid-area: list;
	}
	.side {
		grid-area: side;
		display: grid;
		gap: 14px;
	}
	ol {
		list-style: none;
		display: grid;
		gap: 8px;
	}
	.moment {
		width: 100%;
		text-align: left;
		font: inherit;
		font-size: 0.95rem;
		line-height: 1.5;
		color: var(--text);
		background: none;
		border: 1px solid var(--border);
		border-radius: 8px;
		padding: 12px 14px;
		cursor: pointer;
	}
	.moment:hover {
		background: var(--bg-surface);
	}
	.moment[aria-pressed='true'] {
		background: var(--bg-hover);
		border-color: var(--accent);
	}
	.when {
		display: block;
		font-weight: 600;
	}
	.when span {
		font-weight: 400;
		color: #a5a5b4;
		margin-left: 6px;
	}
	.swing {
		display: block;
		color: #a5a5b4;
	}
	.controls {
		display: flex;
		gap: 12px;
		align-items: center;
	}
	.play {
		font: inherit;
		font-weight: 600;
		color: #fff;
		background: var(--accent-dim);
		border: 0;
		border-radius: 8px;
		padding: 10px 16px;
		min-height: 44px;
		cursor: pointer;
		flex-shrink: 0;
	}
	input {
		flex: 1;
		min-width: 0;
		height: 44px;
		accent-color: var(--accent);
	}
	.clock {
		font-variant-numeric: tabular-nums;
		min-width: 3em;
	}
	.feed {
		min-height: 120px;
	}
	button:focus-visible,
	input:focus-visible {
		outline: 2px solid var(--gold);
		outline-offset: 2px;
	}
	@media (max-width: 900px) {
		.player {
			grid-template-columns: minmax(0, 1fr);
			grid-template-areas: 'list' 'map' 'side';
			grid-template-rows: none;
		}
	}
</style>
