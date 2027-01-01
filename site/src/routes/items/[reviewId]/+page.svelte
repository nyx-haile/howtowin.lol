<script lang="ts">
	import { onMount } from 'svelte';
	import Minimap from '$lib/game/components/Minimap.svelte';
	import GoldSwing from '$lib/game/components/GoldSwing.svelte';
	import ItemIcon from '$lib/game/components/ItemIcon.svelte';
	import { championName } from '$lib/game/champions';
	import { clock, goldDiffSeries, participantById, stateAt } from '$lib/game/replay';
	import { firstMoment, points, signed, type ItemJob, type ItemOption } from '$lib/game/itemReview';
	import type { PageData } from './$types';

	export let data: PageData;
	$: ({ review } = data);
	$: replay = review.replay;
	$: me = participantById(replay, review.playerId);

	const LEAD_IN_S = 60;
	const SPEED = 12; // game seconds per real second
	let index = firstMoment(data.review);
	let phase: 'intro' | 'choose' | 'reveal' = 'intro';
	let picked: ItemJob | null = null;
	let now = data.review.moments[index].t - LEAD_IN_S;
	let playing = false;

	$: moment = review.moments[index];
	$: startT = Math.max(0, moment.t - LEAD_IN_S);
	$: endT = Math.min(replay.durationS, moment.t + review.playForwardS);
	$: view = stateAt(replay, now);
	$: board = stateAt(replay, moment.t);
	$: enemies = board.champions.filter((c) => c.participant.team !== review.team);
	$: marks = replay.events.filter((e) => e.t > startT && e.t <= now && e.type !== 'building');
	$: series = goldDiffSeries(replay, review.team);
	$: physical = Math.round(moment.situation.enemy_physical_share * 100);
	$: bought = moment.options.find((o) => o.job === moment.job);
	$: chosen = moment.options.find((o) => o.job === picked);
	$: best = moment.options.find((o) => o.job === moment.best);
	$: reach = Math.max(
		10,
		...moment.options.flatMap((o) =>
			o.effect ? [Math.abs(pts(o.effect.low)), Math.abs(pts(o.effect.high))] : []
		)
	);
	$: pts = (z: number) => points(moment.situation.ahead, z);
	$: at = (z: number) => 50 + (50 * pts(z)) / reach;

	const ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];

	let raf = 0;
	let last = 0;
	function tick(ts: number) {
		if (!playing) return;
		const stopAt = phase === 'intro' ? moment.t : endT;
		now = Math.min(stopAt, now + (last ? (ts - last) / 1000 : 0) * SPEED);
		last = ts;
		if (now >= stopAt) {
			playing = false;
			if (phase === 'intro') phase = 'choose';
			return;
		}
		raf = requestAnimationFrame(tick);
	}
	function play() {
		if (phase === 'reveal' && now >= endT) now = moment.t;
		playing = true;
		last = 0;
		raf = requestAnimationFrame(tick);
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
		phase = 'reveal';
		now = moment.t;
		play();
	}
	function open(i: number) {
		pause();
		index = i;
		picked = null;
		phase = 'intro';
		now = Math.max(0, review.moments[i].t - LEAD_IN_S);
		play();
	}
	onMount(() => {
		play();
		return pause;
	});

	function seek(e: Event & { currentTarget: HTMLInputElement }) {
		pause();
		now = +e.currentTarget.value;
	}
	function names(o: ItemOption) {
		return o.items.map((i) => i.name).join(', ');
	}
</script>

<svelte:head>
	<title>Item choices — howtowin.lol</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<div class="page">
	<header>
		<a class="muted" href="/items">← games</a>
		<h1>
			<span class="clock">{clock(now)}</span>
			You are {me ? championName(me.champion) : 'this player'}
			<span class="result" class:won={replay.winner === review.team}>
				{replay.winner === review.team ? 'win' : 'loss'}
			</span>
		</h1>
		<nav aria-label="Items finished this game">
			{#each review.moments as m, i (i)}
				<button type="button" class:on={i === index} on:click={() => open(i)}>
					{clock(m.t)} · {ORDINAL[m.slot - 1]} item
				</button>
			{/each}
		</nav>
	</header>

	<div class="grid">
		<div class="map-col">
			<Minimap {replay} state={view} team={review.team} {marks} />
			{#if phase === 'choose'}
				<p class="paused">Paused at {clock(moment.t)}. Everything on the map was recorded then.</p>
			{:else}
				<div class="scrub">
					<button type="button" class="ghost" on:click={playing ? pause : play}>
						{playing ? 'Pause' : '▶ Play'}
					</button>
					<input
						type="range"
						min={phase === 'intro' ? startT : moment.t}
						max={phase === 'intro' ? moment.t : endT}
						step="1"
						value={now}
						on:input={seek}
						aria-label="Replay time"
					/>
				</div>
				<p class="muted small">
					Riot records positions once a minute. In between, movement is a straight-line guess.
				</p>
			{/if}
			{#if phase === 'reveal'}
				<GoldSwing {series} from={moment.t} to={endT} />
			{/if}
		</div>

		<aside>
			{#if phase === 'intro'}
				<p>The replay stops when you're about to finish your {ORDINAL[moment.slot - 1]} item.</p>
				<button type="button" class="link" on:click={skip}>Skip to the choice →</button>
			{:else}
				<section>
					<h2>Who you're building against</h2>
					<ul class="enemies">
						{#each enemies as e (e.participant.id)}
							<li>
								<span>{championName(e.participant.champion)}</span>
								<span class="muted">level {e.level}</span>
								<span class="muted">{(e.gold / 1000).toFixed(1)}k gold</span>
							</li>
						{/each}
					</ul>
					<div class="split" role="img" aria-label="{physical}% of their damage is physical">
						<span class="phys" style="width:{physical}%"></span>
						<span class="mag" style="width:{100 - physical}%"></span>
					</div>
					<p class="small">
						Their damage so far: <b class="c-phys">{physical}% physical</b>,
						<b class="c-mag">{100 - physical}% magic</b>
					</p>
					<p class="small">
						On average they have {Math.round(moment.situation.enemy_armor)} armor and
						{Math.round(moment.situation.enemy_mr)} magic resist. You have
						{Math.round(moment.situation.own_armor)} and {Math.round(moment.situation.own_mr)}.
					</p>
					<p class="small">
						Their life steal and omnivamp add up to {Math.round(moment.situation.enemy_sustain)}%.
						Riot doesn't record healing from abilities, so judge that yourself.
					</p>
				</section>

				{#if phase === 'choose'}
					<section>
						<p class="q">What should your {ORDINAL[moment.slot - 1]} item do for you here?</p>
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
									{#if o.items.length}
										<span class="items">
											{#each o.items as item (item.id)}
												<ItemIcon {item} patch={replay.patch} />
											{/each}
											<span class="muted small">{names(o)}</span>
										</span>
									{/if}
								</button>
							{/each}
						</div>
						<button type="button" class="primary" disabled={!picked} on:click={reveal}>
							Lock it in and play on
						</button>
					</section>
				{:else}
					<section>
						<p class="q">
							{#if moment.verdict === 'clear' && best}
								{picked === moment.best ? 'You saw it.' : 'Look at this one again.'}
								"{best.label}" has gone clearly better from here.
							{:else if moment.verdict === 'close'}
								No clear winner here. Several of these work.
							{:else if moment.verdict === 'thin'}
								Too few similar games to compare these.
							{:else}
								We can't rate this one yet.
							{/if}
						</p>
						<p>
							You bought <b>{moment.item.name}</b> at {clock(moment.boughtAt)}{bought
								? ` ("${bought.label}")`
								: ''}.
							{#if chosen && chosen.job !== moment.job}This time you'd go for "{chosen.label}".{/if}
						</p>
						{#if moment.verdict === 'clear' || moment.verdict === 'close'}
							<h2>
								Win chance four minutes later, compared with what you bought
								{#if review.illustrative}<span class="tag">made-up numbers</span>{/if}
							</h2>
							<ul class="effects">
								{#each moment.options.filter((o) => o.effect) as o (o.job)}
									<li class:best={o.job === moment.best}>
										<span>{o.label}{o.job === picked ? ' · your pick' : ''}</span>
										{#if o.effect && o.job !== moment.job}
											<span class="axis">
												<span
													class="range"
													style="left:{at(o.effect.low)}%;width:{at(o.effect.high) -
														at(o.effect.low)}%"
												></span>
												<span class="dot" style="left:{at(o.effect.effect)}%"></span>
											</span>
											<span class="n">{signed(pts(o.effect.effect))} pts</span>
										{:else}
											<span class="axis"></span>
											<span class="n muted">bought</span>
										{/if}
									</li>
								{/each}
							</ul>
							<p class="muted small">
								The bar is the range we're fairly sure of. Your teammates' play moves these numbers
								too, so read them as a pattern across games.
							</p>
						{:else if moment.verdict === 'unproven'}
							<p class="muted small">
								{moment.reason === 'patch'
									? `Items have changed since the games we learned from (patch ${review.evidence.patches.join(', ')}).`
									: `We learned from ${review.evidence.games.toLocaleString()} games, and that isn't enough to tell these choices apart.`}
							</p>
						{/if}
						{#if index + 1 < review.moments.length}
							<button type="button" class="primary" on:click={() => open(index + 1)}>
								Next item →
							</button>
						{/if}
					</section>
				{/if}
			{/if}
		</aside>
	</div>

	{#if review.illustrative}
		<p class="muted small foot">
			Sample. The game is real (patch {replay.patch.split('.').slice(0, 2).join('.')}). The
			comparison numbers are made up to show how a rated choice will look.
		</p>
	{/if}
</div>

<style>
	.page {
		max-width: 1080px;
		display: flex;
		flex-direction: column;
		gap: 18px;
	}
	header {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	h1 {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 12px;
		font-size: 1.05rem;
		font-weight: 500;
	}
	.clock {
		font-size: 1.8rem;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
	}
	.result {
		color: var(--loss);
		font-size: 0.85rem;
	}
	.result.won {
		color: var(--win);
	}
	nav {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
	}
	button {
		font: inherit;
		cursor: pointer;
	}
	nav button,
	.ghost {
		background: none;
		border: 1px solid var(--border);
		border-radius: 6px;
		color: var(--text-muted);
		padding: 6px 12px;
		font-size: 0.85rem;
		white-space: nowrap;
	}
	nav button.on {
		color: var(--text);
		border-color: var(--accent);
	}
	.muted {
		color: var(--text-muted);
	}
	.small {
		font-size: 0.85rem;
		line-height: 1.5;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
		gap: 28px;
		align-items: start;
	}
	@media (max-width: 860px) {
		.grid {
			grid-template-columns: 1fr;
		}
	}
	.map-col,
	aside,
	section {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	aside {
		gap: 24px;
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
		accent-color: var(--gold);
	}
	h2 {
		font-size: 0.9rem;
		font-weight: 600;
		color: var(--text-muted);
	}
	.tag {
		color: var(--gold);
		font-weight: 400;
		margin-left: 6px;
	}
	ul {
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.enemies li {
		display: grid;
		grid-template-columns: 1fr 5em 6em;
		font-size: 0.92rem;
		font-variant-numeric: tabular-nums;
	}
	.split {
		display: flex;
		gap: 2px;
		height: 10px;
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
	.q {
		font-size: 1.15rem;
		font-weight: 600;
		line-height: 1.4;
	}
	.options {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	.option {
		display: flex;
		flex-direction: column;
		gap: 6px;
		text-align: left;
		background: var(--bg-surface);
		border: 1px solid var(--border);
		border-radius: 8px;
		color: var(--text);
		padding: 10px 14px;
	}
	.option:hover {
		background: var(--bg-hover);
	}
	.option.on {
		border-color: var(--accent);
		background: color-mix(in srgb, var(--accent) 18%, var(--bg-surface));
	}
	.items {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px;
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
	}
	.effects li {
		display: grid;
		grid-template-columns: 11em 1fr 4.5em;
		gap: 10px;
		align-items: center;
		font-size: 0.88rem;
	}
	.effects .best {
		font-weight: 600;
	}
	.axis {
		position: relative;
		height: 14px;
		background: linear-gradient(var(--text-muted), var(--text-muted)) center / 1px 100% no-repeat;
	}
	.range {
		position: absolute;
		top: 5px;
		height: 4px;
		border-radius: 2px;
		background: color-mix(in srgb, var(--accent) 60%, transparent);
	}
	.dot {
		position: absolute;
		top: 2px;
		width: 10px;
		height: 10px;
		margin-left: -5px;
		border-radius: 50%;
		background: var(--accent);
	}
	.n {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.foot {
		border-top: 1px solid var(--border);
		padding-top: 12px;
	}
</style>
