<script lang="ts">
	import { championName } from '../champions';
	import { clock, participantById } from '../replay';
	import type { GameEvent, GameReplay } from '../types';
	import Portrait from './Portrait.svelte';

	/** The kill feed: what the replay just played, newest first. */
	export let replay: GameReplay;
	export let events: GameEvent[];
	export let limit = 4;

	const MONSTER: Record<string, string> = {
		DRAGON: 'a dragon',
		RIFTHERALD: 'Rift Herald',
		BARON_NASHOR: 'Baron Nashor',
		HORDE: 'a Voidgrub',
		ATAKHAN: 'Atakhan'
	};
	const LANE: Record<string, string> = { TOP_LANE: 'top', MID_LANE: 'mid', BOT_LANE: 'bot' };
	$: rows = [...events].reverse().slice(0, limit);
	$: who = (id: number) => participantById(replay, id);

	function text(e: GameEvent): string {
		if (e.type === 'objective') return `took ${MONSTER[e.monster] ?? 'an objective'}`;
		if (e.type === 'building')
			return `${e.owner} side's ${LANE[e.lane] ?? ''} ${e.building === 'TOWER_BUILDING' ? 'tower' : 'inhibitor'} fell`;
		return 'killed';
	}
</script>

<ol aria-label="What just happened">
	{#each rows as e, i (`${e.t}-${e.type}-${i}`)}
		{@const actor = who(e.killer)}
		<li>
			<span class="t">{clock(e.t)}</span>
			{#if e.type === 'building'}
				<span class="muted">{text(e)}</span>
			{:else}
				{#if actor}
					<Portrait champion={actor.champion} patch={replay.patch} team={actor.team} size={24} />
					<span class="sr-only">{championName(actor.champion)}</span>
				{/if}
				<span class="muted">{actor ? text(e) : 'the map killed'}</span>
				{#if e.type === 'kill'}
					{@const victim = who(e.victim)}
					{#if victim}
						<Portrait
							champion={victim.champion}
							patch={replay.patch}
							team={victim.team}
							size={24}
						/>
						<span class="sr-only">{championName(victim.champion)}</span>
					{/if}
				{/if}
			{/if}
		</li>
	{/each}
</ol>

<style>
	ol {
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 5px;
		min-height: 114px;
		font-size: 0.85rem;
	}
	li {
		display: flex;
		align-items: center;
		gap: 8px;
		min-height: 24px;
	}
	.t {
		width: 3em;
		color: var(--text-muted);
		font-variant-numeric: tabular-nums;
	}
	.muted {
		color: var(--text-muted);
	}
	.sr-only {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0, 0, 0, 0);
	}
</style>
