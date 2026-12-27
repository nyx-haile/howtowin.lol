<script lang="ts">
	import { onMount, tick as settle } from 'svelte';
	import EventFeed from './EventFeed.svelte';
	import GameStrip from './GameStrip.svelte';
	import ItemIcon from './ItemIcon.svelte';
	import Minimap from './Minimap.svelte';
	import OptionResults from './OptionResults.svelte';
	import Scoreboard from './Scoreboard.svelte';
	import ScoreBar from './ScoreBar.svelte';
	import { championName } from '../champions';
	import { clock, participantById, stateAt } from '../replay';
	import { firstMoment, type ItemJob, type ItemReview } from '../itemReview';

	/** One player's item choices: watch a minute, choose, see what happened, repeat. */
	export let review: ItemReview;

	const LEAD_IN_S = 60;
	const SPEED = 12; // game seconds per real second
	const ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];

	$: replay = review.replay;
	$: me = participantById(replay, review.playerId);
	$: champion = me ? championName(me.champion) : 'this player';

	let index = firstMoment(review);
	let phase: 'intro' | 'choose' | 'reveal' | 'done' = 'intro';
	let picked: ItemJob | null = null;
	/** Answers so far, one per moment. */
	let locked: (ItemJob | null)[] = review.moments.map(() => null);
	let now = Math.max(0, review.moments[index].t - LEAD_IN_S);
	let playing = false;
	let calm = false; // the visitor asked their system for less motion
	let grid: HTMLElement;

	$: moment = review.moments[index];
	$: startT = Math.max(0, moment.t - LEAD_IN_S);
	$: endT = Math.min(replay.durationS, moment.t + review.playForwardS);
	$: view = stateAt(replay, now);
	$: board = stateAt(replay, moment.t);
	// After the choice, only what came after it.
	$: since = phase === 'reveal' ? moment.t : startT;
	$: played = replay.events.filter((e) => e.t > since && e.t <= now);
	$: marks = phase === 'done' ? [] : played.filter((e) => e.type !== 'building');
	$: physical = Math.round(moment.situation.enemy_physical_share * 100);
	$: pocket = moment.scoreboard?.find((r) => r.id === review.playerId)?.pocket;
	$: label = (i: number) => `${ORDINAL[review.moments[i].slot - 1]} item`;
	$: jobLabel = (m: number, job: ItemJob | null) =>
		review.moments[m].options.find((o) => o.job === job)?.label;
	$: best = moment.options.find((o) => o.job === moment.best);
	$: pins = review.moments.map((m, i) => ({ t: m.t, label: label(i), done: !!locked[i] }));
	$: upNext = nextIndex(locked, index);

	function nextIndex(answers: typeof locked, from: number): number {
		const order = answers.map((_, k) => (from + 1 + k) % answers.length);
		return order.find((k) => k !== from && !answers[k]) ?? -1;
	}

	let raf = 0;
	let last = 0;
	function frame(ts: number) {
		if (!playing) return;
		const stopAt = phase === 'intro' ? moment.t : endT;
		now = Math.min(stopAt, now + (last ? (ts - last) / 1000 : 0) * SPEED);
		last = ts;
		if (now >= stopAt) {
			playing = false;
			if (phase === 'intro') phase = 'choose';
			return;
		}
		raf = requestAnimationFrame(frame);
	}
	function play() {
		if (phase !== 'intro' && now >= endT) now = moment.t;
		playing = true;
		last = 0;
		raf = requestAnimationFrame(frame);
	}
	function pause() {
		playing = false;
		cancelAnimationFrame(raf);
	}
	function skip() {
		pause();
		now = moment.t;
		phase = 'choose';
	}
	function reveal() {
		locked[index] = picked;
		phase = 'reveal';
		now = moment.t;
		if (!calm) play();
		toTop();
	}
	function open(i: number) {
		pause();
		index = i;
		picked = null;
		locked[i] = null;
		phase = 'intro';
		now = Math.max(0, review.moments[i].t - LEAD_IN_S);
		if (calm) skip();
		else play();
		toTop();
	}
	function finish() {
		pause();
		phase = 'done';
		now = replay.durationS;
		toTop();
	}
	/** On a phone the map scrolls away while choosing; bring it back for the replay. */
	async function toTop() {
		await settle();
		if (grid && grid.getBoundingClientRect().top < 0)
			grid.scrollIntoView({ behavior: calm ? 'auto' : 'smooth' });
	}
	function seek(e: Event & { currentTarget: HTMLInputElement }) {
		pause();
		now = +e.currentTarget.value;
	}
	onMount(() => {
		calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
		if (calm) skip();
		else play();
		return pause;
	});
</script>

<div class="stage" bind:this={grid}>
	<GameStrip
		{replay}
		team={review.team}
		{pins}
		until={phase === 'done' ? replay.durationS : now}
		active={phase === 'done' ? null : index}
		onOpen={open}
	/>

	<div class="grid">
		<div class="map-col">
			<div class="screen">
				<ScoreBar {replay} state={view} team={review.team} />
				<Minimap {replay} state={view} team={review.team} {marks} art you={review.playerId} />
			</div>
			{#if phase === 'choose'}
				<p class="paused">
					Paused at {clock(moment.t)}. Riot recorded everything on the map at this moment. It shows
					all ten champions, including any you couldn't see then.
				</p>
			{:else if phase !== 'done'}
				<div class="scrub">
					<button type="button" class="ghost" on:click={playing ? pause : play}>
						{playing ? 'Pause' : 'Play'}
					</button>
					<input
						type="range"
						min={phase === 'intro' ? startT : moment.t}
						max={phase === 'intro' ? moment.t : endT}
						step="1"
						value={now}
						on:input={seek}
						aria-label="Replay time"
						aria-valuetext={clock(now)}
					/>
				</div>
				{#if phase === 'reveal'}
					<EventFeed {replay} events={played} />
				{/if}
				<p class="muted small">
					Riot records positions once a minute. In between, movement is a straight-line guess, drawn
					with a dashed ring.
				</p>
			{/if}
		</div>

		<div class="panel">
			{#if phase === 'intro'}
				<h2>You are {champion}</h2>
				<p>
					You're the one ringed in gold. This is the minute before your {label(index)}. The replay
					stops at {clock(moment.t)}, just before you finished it.
				</p>
				<button type="button" class="link" on:click={skip}>Skip to the choice</button>
				<EventFeed {replay} events={played} />
			{:else if phase === 'choose'}
				<h2>What should your {label(index)} do for you here?</h2>
				{#if moment.scoreboard}
					<Scoreboard
						{replay}
						state={board}
						rows={moment.scoreboard}
						team={review.team}
						playerId={review.playerId}
					/>
				{/if}
				<div class="damage">
					<div class="split" role="img" aria-label="{physical}% of their damage is physical">
						<span class="phys" style="width:{physical}%"></span>
						<span class="mag" style="width:{100 - physical}%"></span>
					</div>
					<p class="small">
						Their damage so far: <b class="c-phys">{physical}% physical</b>,
						<b class="c-mag">{100 - physical}% magic</b>.
						{#if pocket !== undefined}You have {pocket.toLocaleString('en-US')} gold to spend.{/if}
						Riot doesn't record healing from abilities, or free items like boots from a rune.
					</p>
				</div>
				<div class="options">
					{#each moment.options as o (o.job)}
						<button
							type="button"
							class="option"
							class:on={picked === o.job}
							aria-pressed={picked === o.job}
							on:click={() => (picked = o.job)}
						>
							<span class="label">{o.label}</span>
							<span class="items">
								{#each o.items as item (item.id)}
									<ItemIcon {item} patch={replay.patch} size={26} />
								{/each}
							</span>
							<span class="names">{o.items.map((i) => i.name).join(', ')}</span>
						</button>
					{/each}
				</div>
				<button type="button" class="primary" disabled={!picked} on:click={reveal}>
					Lock it in and play on
				</button>
			{:else if phase === 'reveal'}
				<h2>
					{#if moment.verdict === 'clear' && best}
						{#if review.illustrative}
							With these example numbers, "{best.label}" stands out.
						{:else}
							"{best.label}" has gone clearly better from here.
						{/if}
					{:else if moment.verdict === 'close'}
						{#if review.illustrative}
							With these example numbers, several choices work.
						{:else}
							No clear winner here. Several of these work.
						{/if}
					{:else if moment.verdict === 'thin'}
						Too few similar games to compare these.
					{:else}
						We can't rate this one yet.
					{/if}
				</h2>
				<p>
					You picked "{jobLabel(index, locked[index])}". In this game you bought
					<span class="bought"
						><ItemIcon item={moment.item} patch={replay.patch} size={22} />
						<b>{moment.item.name}</b></span
					>
					at {clock(moment.boughtAt)}{jobLabel(index, moment.job)
						? `, which counts as "${jobLabel(index, moment.job)}"`
						: ''}.
				</p>
				<OptionResults {review} {moment} picked={locked[index]} />
				{#if review.illustrative}
					<p class="muted small">
						The notes under each option are real facts from this game. The numbers are invented to
						show the layout, because our ratings are still being tested. Real games show none until
						they pass. In a real review, each bar shows the range we're fairly sure of.
					</p>
				{:else if moment.verdict === 'unproven'}
					<p class="muted small">
						{moment.reason === 'patch'
							? `Items have changed since the games we learned from (patch ${review.evidence.patches.join(', ')}).`
							: `We learned from ${review.evidence.games.toLocaleString('en-US')} games, and that isn't enough to tell these choices apart.`}
					</p>
				{:else}
					<p class="muted small">
						The bar is the range we're fairly sure of. Your teammates' play moves these numbers too,
						so read them as a pattern across games.
					</p>
				{/if}
				{#if upNext >= 0}
					<div class="next">
						<button type="button" class="primary" on:click={() => open(upNext)}>
							Go to your {label(upNext)} at {clock(review.moments[upNext].t)}
						</button>
						<button type="button" class="link" on:click={finish}>Finish here</button>
					</div>
				{:else}
					<button type="button" class="primary" on:click={finish}>Finish the review</button>
				{/if}
			{:else}
				<h2>Your choices next to the real ones</h2>
				<ul class="recap">
					{#each review.moments as m, i (m.t)}
						<li>
							<span class="t">{clock(m.t)}</span>
							{#if locked[i]}
								<span>
									You picked "{jobLabel(i, locked[i])}".
									<span class="bought">
										<ItemIcon item={m.item} patch={replay.patch} size={22} />
										{m.item.name}
									</span>
									was bought.
								</span>
							{:else}
								<button type="button" class="link" on:click={() => open(i)}>
									Try your {label(i)}
								</button>
							{/if}
						</li>
					{/each}
				</ul>
				<p class="muted">
					There is no score and no rank. Each choice stands on its own, and more than one can work.
				</p>
				<slot name="after" />
			{/if}
		</div>
	</div>
</div>

<style>
	.stage {
		display: flex;
		flex-direction: column;
		gap: 14px;
		scroll-margin-top: 8px;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 11fr) minmax(0, 13fr);
		gap: 28px;
		align-items: start;
	}
	@media (max-width: 900px) {
		.grid {
			grid-template-columns: minmax(0, 1fr);
		}
	}
	.map-col,
	.panel {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.panel {
		gap: 14px;
	}
	.screen :global(.rift) {
		border-radius: 0 0 10px 10px;
	}
	h2 {
		font-size: 1.25rem;
		font-weight: 600;
		line-height: 1.35;
	}
	p {
		line-height: 1.55;
	}
	button {
		font: inherit;
		cursor: pointer;
	}
	.muted {
		color: var(--text-muted);
	}
	.small {
		font-size: 0.85rem;
	}
	.paused {
		color: var(--gold);
		font-size: 0.85rem;
	}
	.scrub {
		display: flex;
		gap: 12px;
		align-items: center;
	}
	.scrub input {
		flex: 1;
		min-width: 0;
		accent-color: var(--gold);
	}
	.ghost {
		background: none;
		border: 1px solid var(--border);
		border-radius: 6px;
		color: var(--text);
		padding: 5px 0;
		width: 4.6em;
		font-size: 0.85rem;
	}
	.damage {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.split {
		display: flex;
		gap: 2px;
		height: 8px;
	}
	.split span {
		border-radius: 3px;
	}
	.phys {
		background: #e08a3c;
	}
	.mag {
		background: #4ea1ff;
	}
	.c-phys {
		color: #e08a3c;
	}
	.c-mag {
		color: #4ea1ff;
	}
	.options {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
		gap: 6px;
	}
	.option {
		display: grid;
		grid-template-columns: minmax(0, 1fr) auto;
		align-content: center;
		align-items: center;
		column-gap: 12px;
		text-align: left;
		background: var(--bg-surface);
		border: 1px solid var(--border);
		border-radius: 8px;
		color: var(--text);
		padding: 6px 12px;
	}
	.option:hover {
		background: var(--bg-hover);
	}
	.option.on {
		border-color: var(--accent);
		background: color-mix(in srgb, var(--accent) 22%, var(--bg-surface));
	}
	.option .items {
		display: flex;
		gap: 4px;
	}
	.names {
		grid-column: 1 / -1;
		color: var(--text-muted);
		font-size: 0.82rem;
		line-height: 1.35;
	}
	.primary {
		align-self: flex-start;
		background: var(--accent);
		color: white;
		border: none;
		border-radius: 6px;
		padding: 10px 16px;
	}
	.primary:disabled {
		opacity: 0.45;
		cursor: not-allowed;
	}
	.link {
		align-self: flex-start;
		background: none;
		border: none;
		color: var(--accent);
		padding: 0;
		text-decoration: underline;
		text-underline-offset: 3px;
	}
	.next {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 10px 20px;
	}
	.next .link {
		align-self: center;
	}
	.bought {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		vertical-align: bottom;
	}
	.recap {
		list-style: none;
		display: flex;
		flex-direction: column;
	}
	.recap li {
		display: grid;
		grid-template-columns: 3.4em 1fr;
		padding: 10px 0;
		border-top: 1px solid var(--border);
		line-height: 1.6;
	}
	.recap .link {
		justify-self: start;
	}
	.recap .t {
		color: var(--text-muted);
		font-variant-numeric: tabular-nums;
	}
</style>
