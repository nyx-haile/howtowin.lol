<script lang="ts">
	import { championName } from '$lib/game/champions';
	import { amount, tierName, type Finding, type PlayerReport } from '../report';
	import DeathMap from './DeathMap.svelte';
	import FarmCurve from './FarmCurve.svelte';
	import HabitGames from './HabitGames.svelte';
	import MomentPlayer from './MomentPlayer.svelte';

	/** One habit: the claim, every game behind it, where it happened, what to try. */
	export let finding: Finding;
	export let report: PlayerReport;
	/** Far from normal, but ranks don't differ in it. */
	export let unproven = false;

	$: tier = tierName(report.player.tier);
	$: patch = report.player.patches.at(-1) ?? '';
	$: weak = finding.cue !== null;
	$: against = weak ? finding.wrong_side : finding.measured - finding.wrong_side;
	$: text = (s: string) => s.replace(/\{(\w+)\}/g, (_, key) => championName(key));
	$: next = report.player.next_tier && finding.above !== null ? report.player.next_tier : null;
</script>

<section>
	<h2>{finding.title}</h2>
	<p class="claim">
		{finding.name}: <strong>{amount(finding, finding.you)}</strong> for you,
		<strong>{amount(finding, finding.peers)}</strong>
		for {tier} players on the same champions in games as long{next && finding.above !== null
			? ` and ${amount(finding, finding.above)} for ${tierName(next)}`
			: ''}. You were on the {weak ? 'wrong' : 'better'} side of normal in {against} of {finding.measured}
		games.
	</p>
	<p class="why">
		{finding.why}
		{#if finding.shape}
			{finding.shape.title}: {finding.shape.you}
			{finding.shape.unit}, against {finding.shape.peers} for {tier}.
		{/if}
		{#if finding.split}
			It changes with your champion: {finding.split.a_value} in {finding.split.a_games} games on {text(
				finding.split.a
			)}, {finding.split.b_value} in {finding.split.b_games} games on {finding.split.b}.
		{/if}
	</p>

	{#if finding.root}
		<p class="why">
			The low farm may not be the real problem. You die <strong>{finding.root.you}</strong> times before 14:00,
			against <strong>{finding.root.peers}</strong> for {tier}, and a player who keeps dying gets pushed off the wave.
			So work on the deaths first.
		</p>
	{/if}
	{#if unproven}
		<p class="why">
			This is unusual for {tier}, and it keeps happening. We can't say what it costs you in rank: once game
			length is allowed for, players of higher ranks do this about as much as {tier} players, or only slightly less.
		</p>
	{/if}

	<HabitGames {finding} games={report.games} {patch} {tier} />

	{#if weak && report.curve && finding.key.startsWith('farm')}
		<FarmCurve
			curve={report.curve}
			tier={report.player.tier}
			minutes={finding.key === 'farm_early' ? 14 : 25}
		/>
	{/if}

	{#if finding.moments.length}
		<h3>Where it happened</h3>
		<MomentPlayer moments={finding.moments} games={report.games} replays={report.replays} />
	{/if}

	{#if weak && finding.key === 'time_dead'}
		<h3>Every death</h3>
		<DeathMap deaths={report.deaths} games={report.games} {patch} />
	{/if}

	{#if finding.cue}
		<div class="next">
			<h3>Try this in your next five games</h3>
			<p>{finding.cue}</p>
			{#if finding.root}
				<p>
					Aim for about <strong>{finding.root.peers}</strong> deaths or fewer before 14:00, which is normal for {tier}
					on your champions.
				</p>
			{:else}
				<p>
					Aim for {finding.better > 0 ? 'at least' : 'no more than'}
					<strong>{finding.goal}</strong>, which is normal for {tier} on your champions.
				</p>
			{/if}
		</div>
	{/if}
</section>

<style>
	section {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 18px;
	}
	h2 {
		font-size: clamp(1.5rem, 3vw, 2rem);
		line-height: 1.15;
		letter-spacing: -0.02em;
		text-wrap: balance;
	}
	h3 {
		font-size: 1.1rem;
	}
	.claim {
		font-size: 1.1rem;
		max-width: 68ch;
	}
	.why {
		color: #a5a5b4;
		max-width: 68ch;
		margin-top: -10px;
	}
	.next {
		background: var(--bg-hover);
		border-radius: 10px;
		padding: 20px 22px;
		display: grid;
		gap: 6px;
	}
	.next p {
		max-width: 68ch;
	}
</style>
