/**
 * "Mi tablero": the user's own ordered list of prospects with notes, kept in this browser
 * (localStorage). Free, private, no account. Reads/writes are guarded: private windows or
 * blocked storage simply start empty.
 */
import { useCallback, useEffect, useState } from "react";

export interface MyBoardEntry {
  athlete_id: number;
  name: string;
  team: string;
  note: string;
}

const KEY = "nba-draft-ai:my-board";
const EVENT = "my-board-changed";

function read(): MyBoardEntry[] {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as MyBoardEntry[]) : [];
  } catch {
    return [];
  }
}

function write(entries: MyBoardEntry[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(entries));
  } catch {
    /* storage unavailable: keep working in memory for this page */
  }
  window.dispatchEvent(new Event(EVENT));
}

export function useMyBoard() {
  const [entries, setEntries] = useState<MyBoardEntry[]>(read);
  useEffect(() => {
    const sync = () => setEntries(read());
    window.addEventListener(EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  const save = useCallback((next: MyBoardEntry[]) => {
    setEntries(next);
    write(next);
  }, []);
  return {
    entries,
    has: (id: number) => entries.some((e) => e.athlete_id === id),
    add: (e: Omit<MyBoardEntry, "note">) =>
      save(entries.some((x) => x.athlete_id === e.athlete_id) ? entries : [...entries, { ...e, note: "" }]),
    remove: (id: number) => save(entries.filter((e) => e.athlete_id !== id)),
    move: (i: number, delta: number) => {
      const j = i + delta;
      if (j < 0 || j >= entries.length) return;
      const next = [...entries];
      [next[i], next[j]] = [next[j], next[i]];
      save(next);
    },
    setNote: (id: number, note: string) =>
      save(entries.map((e) => (e.athlete_id === id ? { ...e, note } : e))),
  };
}
