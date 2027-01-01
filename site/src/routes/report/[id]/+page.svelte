<script lang="ts">
	import Portrait from '$lib/game/components/Portrait.svelte';
	import { championName } from '$lib/game/champions';
	import FindingSection from '$lib/report/components/FindingSection.svelte';
	import { amount, tierName } from '$lib/report/report';
	import type { PageData } from './$types';

	export let data: PageData;
	$: report = data.report;
	$: player = report.player;
	$: tier = tierName(player.tier);
	$: patch = player.patches.at(-1) ?? '';
	$: unusual = report.unusual ?? [];
	$: pool = report.champions.pool;
	$: percent = (n: number) => `${Math.round(n * 100)}%`;
	$: gold = (n: number) => `${n >= 0 ? '+' : '−'}${Math.abs(n).toLocaleString('en-US')}`;
</script>

<svelte:head>
	<title>{player.label}: coaching report</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<article>
	<header>
		<h1>{player.label}</h1>
		<p>
			{player.games} {player.normals ? '' : 'ranked '}{player.role_name} games{player.normals
				? ` (${player.games - player.normals} ranked, ${player.normals} normal)`
				: ''}, patches {player.patches[0]} to {patch}: {player.wins} wins, {player.games -
				player.wins} losses. Compared with {tier} players in the same role, on the same champions, in games of the same length.
		</p>
		{#if report.illustrative}
			<p class="note">These games are made up, to show what a report looks like.</p>
		{/if}
		{#if player.normals}
			<p class="note">
				The comparison games are all ranked. People ward a little less and play a little looser in normals,
				so read small gaps loosely.
			</p>
		{/if}
		{#if !report.evidence.same_season}
			<p class="note">
				The comparison games are from an older season (patches {report.evidence.patches[0]} to {report.evidence.patches.at(
					-1
				)}), so the {tier} numbers may be off for the current game. Your own numbers are exact.
			</p>
		{/if}
	</header>

	{#if report.focus.length + unusual.length === 0}
		<section class="plain">
			<h2>No habit stands out as holding you back</h2>
			<p>
				In these {player.games} games, nothing we can measure is clearly behind {tier}. The closest
				ones are listed further down. More games would sharpen this.
			</p>
		</section>
	{/if}
	{#each report.focus as finding (finding.key)}
		<FindingSection {finding} {report} />
	{/each}
	{#each unusual as finding (finding.key)}
		<FindingSection {finding} {report} unproven />
	{/each}

	{#if report.strengths.length}
		<section class="plain">
			<h2>What you already do well</h2>
			<ul class="strengths">
				{#each report.strengths as s (s.key)}
					<li>
						<strong>{s.title}.</strong>
						{s.name}: {amount(s, s.you)}, against {amount(s, s.peers)} for {tier}. Better than
						normal in {s.measured - s.wrong_side} of {s.measured} games.
					</li>
				{/each}
			</ul>
		</section>
	{/if}

	<section class="plain">
		<h2>Champions to try</h2>
		{#if report.champions.try.length}
			<ul class="try">
				{#each report.champions.try as t (t.champion)}
					<li>
						<Portrait champion={t.champion} {patch} team="blue" size={56} />
						<div>
							<h3>{championName(t.champion)}</h3>
							<p>
								{percent(t.share)} of {player.role_name} players who play {championName(t.because)}
								also play this, against {percent(t.everyone)} of all {player.role_name} players.
								{t.fit ?? ''}
							</p>
						</div>
					</li>
				{/each}
			</ul>
			<p class="small">
				These come from what players with a pool like yours also pick up. They are ideas to test,
				not a forecast that you win more on them.
			</p>
		{:else}
			<p>Nothing stands out for a pool like yours yet.</p>
		{/if}
		<h3>What you played</h3>
		<table>
			<thead>
				<tr><th>Champion</th><th>Games</th><th>Wins</th><th>Gold lead at 14:00</th></tr>
			</thead>
			<tbody>
				{#each pool as p (p.champion)}
					<tr>
						<td>{championName(p.champion)}</td>
						<td>{p.games}</td>
						<td>{p.wins}</td>
						<td>{gold(p.gold14)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
		<p class="small">Gold lead is the average against your lane opponent.</p>
	</section>

	<section class="plain">
		<h2>What we checked and left out</h2>
		{#if report.ordinary.length}
			<table>
				<thead><tr><th>Close to normal for {tier}</th><th>You</th><th>{tier}</th></tr></thead>
				<tbody>
					{#each report.ordinary as o (o.name)}
						<tr><td>{o.name}</td><td>{o.you}</td><td>{o.peers}</td></tr>
					{/each}
				</tbody>
			</table>
		{/if}
		{#if report.unproven.length}
			<p>
				We also looked at these, but they change too much from game to game to call a habit from {player.games}
				games: {report.unproven.map((u) => u[0].toLowerCase() + u.slice(1)).join(', ')}.
			</p>
		{/if}
		<p>
			This report doesn't judge your item choices or single recalls. We tested both, and they say too little
			about a player to be useful. That isn't a sign that yours are fine.
		</p>
		<p class="small">
			Normal comes from {report.evidence.games.toLocaleString('en-US')} ranked games across every rank.
			Each habit repeats from game to game, and players of higher ranks do it differently unless its section says
			otherwise. That is a pattern between ranks. It doesn't prove that changing the habit makes you climb.
		</p>
	</section>
</article>

<style>
	article {
		max-width: 1040px;
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 64px;
	}
	header {
		display: grid;
		gap: 6px;
	}
	h1 {
		font-size: 1.1rem;
		font-weight: 600;
	}
	header p {
		color: #a5a5b4;
		max-width: 68ch;
	}
	header .note {
		color: var(--gold);
	}
	.plain {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 14px;
	}
	.plain > p {
		max-width: 68ch;
	}
	h2 {
		font-size: 1.5rem;
		line-height: 1.2;
		letter-spacing: -0.02em;
	}
	h3 {
		font-size: 1.05rem;
	}
	ul {
		list-style: none;
		display: grid;
		gap: 12px;
	}
	.strengths li {
		max-width: 68ch;
	}
	.try {
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
		gap: 24px;
	}
	.try li {
		display: flex;
		gap: 14px;
		align-items: flex-start;
	}
	.try p {
		font-size: 0.95rem;
		color: #c0c0cc;
	}
	table {
		border-collapse: collapse;
		width: 100%;
		max-width: 620px;
		font-size: 0.95rem;
	}
	th,
	td {
		text-align: left;
		padding: 7px 12px 7px 0;
		border-bottom: 1px solid var(--border);
		font-weight: 400;
		font-variant-numeric: tabular-nums;
	}
	th {
		color: #a5a5b4;
	}
	.small {
		font-size: 0.9rem;
		color: #a5a5b4;
	}
</style>
