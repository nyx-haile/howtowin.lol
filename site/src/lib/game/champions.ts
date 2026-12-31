/** Champion display names and Data Dragon portraits. */
const DISPLAY: Record<string, string> = {
	MissFortune: 'Miss Fortune',
	Kaisa: "Kai'Sa",
	KSante: "K'Sante",
	Khazix: "Kha'Zix",
	Chogath: "Cho'Gath",
	Velkoz: "Vel'Koz",
	Belveth: "Bel'Veth",
	MonkeyKing: 'Wukong',
	JarvanIV: 'Jarvan IV',
	LeeSin: 'Lee Sin',
	XinZhao: 'Xin Zhao',
	TwistedFate: 'Twisted Fate',
	AurelionSol: 'Aurelion Sol',
	DrMundo: 'Dr. Mundo',
	MasterYi: 'Master Yi',
	TahmKench: 'Tahm Kench',
	RekSai: "Rek'Sai",
	KogMaw: "Kog'Maw",
	FiddleSticks: 'Fiddlesticks',
	Nunu: 'Nunu & Willump',
	RenataGlasc: 'Renata Glasc'
};

/** Match data and the image files spell one champion differently. */
const file = (key: string) => (key === 'FiddleSticks' ? 'Fiddlesticks' : key);

export function championName(key: string): string {
	return DISPLAY[key] ?? key;
}

/** Data Dragon version for a match's "14.15.607.22" game version. */
export function ddragonVersion(patch: string): string {
	const [major, minor] = patch.split('.');
	return `${major}.${minor}.1`;
}

export function portraitUrl(key: string, patch: string): string {
	return `https://ddragon.leagueoflegends.com/cdn/${ddragonVersion(patch)}/img/champion/${file(key)}.png`;
}

export function initials(key: string): string {
	const name = championName(key).replace(/[^A-Za-z ]/g, '');
	const parts = name.split(' ').filter(Boolean);
	return (parts.length > 1 ? parts[0][0] + parts[1][0] : name.slice(0, 2)).toUpperCase();
}

/** The game's own minimap, and the corners it covers in game units. */
export const MAP_ART = { left: -120, top: 14980, width: 14990, height: 15100 };
export function mapUrl(patch: string): string {
	return `https://ddragon.leagueoflegends.com/cdn/${ddragonVersion(patch)}/img/map/map11.png`;
}

export function artUrl(key: string): string {
	return `https://ddragon.leagueoflegends.com/cdn/img/champion/centered/${file(key)}_0.jpg`;
}
