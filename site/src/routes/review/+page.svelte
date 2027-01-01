<script lang="ts">
	import WaitlistForm from '$lib/WaitlistForm.svelte';
	import GameStrip from '$lib/game/components/GameStrip.svelte';
	import ItemIcon from '$lib/game/components/ItemIcon.svelte';
	import Minimap from '$lib/game/components/Minimap.svelte';
	import OptionResults from '$lib/game/components/OptionResults.svelte';
	import ScoreBar from '$lib/game/components/ScoreBar.svelte';
	import Scoreboard from '$lib/game/components/Scoreboard.svelte';
	import { artUrl } from '$lib/game/champions';
	import { firstMoment } from '$lib/game/itemReview';
	import { clock, stateAt } from '$lib/game/replay';
	import { samples } from '$lib/game/walkthrough';

	const COUNT = ['no', 'one', 'two', 'three', 'four', 'five', 'six'];
	const ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];

	// The steps below are drawn by the review's own components from the first
	// sample, so they can't drift from what a visitor gets when they play it.
	const { review } = samples[0];
	const { replay } = review;
	const moment = review.moments[firstMoment(review)];
	const lead = stateAt(replay, moment.t - 8);
	const board = stateAt(replay, moment.t);
	const patch = replay.patch.split('.').slice(0, 2).join('.');
</script>

<svelte:head>
	<title>Review a sample game — howtowin.lol</title>
	<meta
		name="description"
		content="Post-game coaching for League of Legends. Replay a sample ranked game, stop before each item, and decide what it should do. No login."
	/>
</svelte:head>

<div class="page">
	<header>
		<h1>Review a sample game</h1>
		<p>
			The replay stops just before a player finishes an item and asks what that item should do. You
			choose, then watch the next four minutes. Pick a seat to start.
		</p>
	</header>

	<ul class="seats">
		{#each samples as s (s.slug)}
			{@const won = s.review.replay.winner === s.review.team}
			<li>
				<a href="/review/{s.slug}" style="--art:url({artUrl(s.champion)})">
					<span class="who">
						<strong>{s.name}</strong>
						<span
							>{s.role} · <span class="result" class:won>{won ? 'Victory' : 'Defeat'}</span></span
						>
					</span>
					<GameStrip
						replay={s.review.replay}
						team={s.review.team}
						pins={s.review.moments.map((m) => ({ t: m.t, label: '', done: false }))}
					/>
					<span class="go">
						<b>Play as {s.name}</b>
						<span>{COUNT[s.review.moments.length]} item choices</span>
					</span>
				</a>
			</li>
		{/each}
	</ul>
	<p class="note">
		<b>These are fixed samples.</b> Both seats come from one real ranked game on patch {patch}, {clock(
			replay.durationS
		)} long, shown without player names. There's no login, and nothing here looks up a player. The graph
		is the team's gold lead, and each gold line is a pause.
	</p>

	<section>
		<h2>How a review goes</h2>
		<ol class="steps">
			<li>
				<h3>Watch the minute before</h3>
				<p>Champions move on the map with the health and mana Riot recorded.</p>
				<div class="frame">
					<ScoreBar {replay} state={lead} team={review.team} />
					<Minimap {replay} state={lead} team={review.team} art you={review.playerId} />
				</div>
			</li>
			<li>
				<h3>Say what the item should do</h3>
				<p>
					You see the enemies' items and resists. Every option is a job, and most have several items
					that do it.
				</p>
				<div class="frame pad">
					{#if moment.scoreboard}
						<Scoreboard
							{replay}
							state={board}
							rows={moment.scoreboard}
							team={review.team}
							playerId={review.playerId}
						/>
					{/if}
					<p class="q">What should your {ORDINAL[moment.slot - 1]} item do for you here?</p>
					<ul class="jobs">
						{#each moment.options as o (o.job)}
							<li>
								<span>{o.label}</span>
								<span class="icons">
									{#each o.items as item (item.id)}
										<ItemIcon {item} patch={replay.patch} size={24} named />
									{/each}
								</span>
							</li>
						{/each}
					</ul>
				</div>
			</li>
			<li>
				<h3>See what happened</h3>
				<p>The game plays on. Each option shows the facts behind it and how it compares.</p>
				<div class="frame">
					<OptionResults {review} {moment} />
				</div>
			</li>
		</ol>
	</section>

	<section class="facts">
		<div>
			<h2>What's real here</h2>
			<dl>
				<dt><span class="key solid"></span>Recorded by Riot</dt>
				<dd>
					Positions, health, mana, gold and stats on every minute. Every kill, tower and item
					bought. The replay always stops on one of these minutes. Free items, like boots from a
					rune, aren't recorded.
				</dd>
				<dt><span class="key dashed"></span>Estimated</dt>
				<dd>Movement between minutes, and the seconds until a dead champion is back.</dd>
				<dt><span class="key hatched"></span>Made up</dt>
				<dd>
					The win chance numbers. Our ratings are still being tested, so real games show none until
					they pass.
				</dd>
			</dl>
		</div>
		<div>
			<h2>What it won't do</h2>
			<ul class="plain">
				<li>It only opens finished games. There's no overlay and nothing during a match.</li>
				<li>It doesn't tell you what to buy. You always get several choices.</li>
				<li>It gives players no score, rank or leaderboard.</li>
				<li>It shows other players as champions, never by name.</li>
			</ul>
		</div>
	</section>

	<section class="wait">
		<h2>Want this for your own games?</h2>
		<p>
			We're waiting for production API access from Riot Games. Leave your email and we'll write when
			it opens.
		</p>
		<WaitlistForm source="review" maxWidth="520px" />
	</section>
</div>

<style>
	.page {
		max-width: 1160px;
		display: flex;
		flex-direction: column;
		gap: 28px;
	}
	header {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	h1 {
		font-size: 1.9rem;
		line-height: 1.2;
		letter-spacing: -0.02em;
	}
	header p {
		max-width: 60ch;
		color: var(--text-muted);
	}
	h2 {
		font-size: 1.15rem;
	}
	h3 {
		font-size: 1rem;
	}
	ul,
	ol {
		list-style: none;
	}
	.seats {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr));
		gap: 16px;
	}
	.seats a {
		display: flex;
		flex-direction: column;
		justify-content: space-between;
		gap: 18px;
		min-height: 260px;
		padding: 18px 20px;
		border-radius: 10px;
		border: 1px solid var(--border);
		color: var(--text);
		background:
			linear-gradient(180deg, rgba(10, 10, 15, 0.25) 0%, rgba(10, 10, 15, 0.92) 68%),
			var(--art) center 18% / cover no-repeat,
			var(--bg-surface);
	}
	.seats a:hover {
		border-color: var(--gold);
	}
	.who {
		display: flex;
		flex-direction: column;
		text-shadow: 0 1px 6px #000;
	}
	.who strong {
		font-size: 1.5rem;
		line-height: 1.2;
	}
	.result {
		color: #ff8b8b;
	}
	.result.won {
		color: #5fe08f;
	}
	.go {
		display: flex;
		justify-content: space-between;
		align-items: center;
	}
	.go b {
		font-weight: 600;
		background: var(--accent);
		color: white;
		border-radius: 6px;
		padding: 8px 14px;
	}
	.go span {
		color: #b9b9c4;
		font-size: 0.9rem;
	}
	.note {
		color: var(--text-muted);
		font-size: 0.9rem;
		max-width: 78ch;
		margin-top: -12px;
	}
	.note b {
		color: var(--gold);
		font-weight: 600;
	}
	section {
		display: flex;
		flex-direction: column;
		gap: 14px;
		border-top: 1px solid var(--border);
		padding-top: 24px;
	}
	.steps {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
		gap: 24px;
	}
	.steps > li {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.steps p {
		color: var(--text-muted);
		font-size: 0.92rem;
	}
	.frame {
		margin-top: 6px;
	}
	.frame :global(.rift) {
		border-radius: 0 0 10px 10px;
	}
	.pad {
		background: var(--bg-surface);
		border-radius: 10px;
		padding: 14px 16px;
	}
	.pad .q {
		color: var(--text);
		margin-top: 16px;
		font-weight: 600;
		margin-bottom: 8px;
	}
	.jobs li {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 10px;
		min-height: 42px;
		border-top: 1px solid var(--border);
		font-size: 0.92rem;
	}
	.icons {
		display: flex;
		gap: 4px;
	}
	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
		gap: 32px;
	}
	.facts > div {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	dt {
		display: flex;
		align-items: center;
		gap: 10px;
		font-weight: 600;
	}
	dd {
		color: var(--text-muted);
		font-size: 0.92rem;
		margin: 2px 0 12px 28px;
	}
	.key {
		width: 18px;
		height: 18px;
		border-radius: 50%;
		border: 3px solid #4ea1ff;
	}
	.key.dashed {
		border-style: dashed;
		border-width: 2px;
		opacity: 0.75;
	}
	.key.hatched {
		border: 1px dashed var(--gold);
		border-radius: 4px;
		background: repeating-linear-gradient(
			-45deg,
			transparent 0 3px,
			color-mix(in srgb, var(--gold) 55%, transparent) 3px 4px
		);
	}
	.plain {
		display: flex;
		flex-direction: column;
		gap: 10px;
		color: var(--text-muted);
		font-size: 0.95rem;
	}
	.wait p {
		color: var(--text-muted);
	}
</style>
