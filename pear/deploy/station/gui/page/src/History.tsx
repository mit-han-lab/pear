import {useRef, useState} from 'react';
import {ChevronRight, Clock3} from 'lucide-react';
import {Api} from './api';
import {countTags, hasTag, TagChip} from './Tags';
import type {Annotation, StreamEvent, Task} from './protocol';
import './History.css';

/** The saved tasks, the one opened and its stored events. */
export function useHistory(refreshTags: () => void, showError: (message: string) => void) {
  const [rows, setRows] = useState<Task[]>([]);
  const [opened, setOpened] = useState<Task | null>(null);
  const [pastEvents, setPastEvents] = useState<StreamEvent[]>([]);
  const [tagFilter, setTagFilter] = useState<string[]>([]);
  const openRequest = useRef(0);
  const openAbort = useRef<AbortController | null>(null);
  const loadRequest = useRef(0);

  function cancelOpen() {
    openRequest.current += 1;
    openAbort.current?.abort();
    openAbort.current = null;
  }

  async function load() {
    cancelOpen();
    setOpened(null);
    setPastEvents([]);
    const request = ++loadRequest.current;
    try {
      const next = await Api.get<Task[]>('/api/history');
      if (request === loadRequest.current) setRows(next);
    } catch (e) {
      if (request === loadRequest.current) showError((e as Error).message);
    }
  }

  /** Opens a task with its events. */
  async function open(task: Task) {
    cancelOpen();
    const request = openRequest.current;
    const controller = new AbortController();
    openAbort.current = controller;
    setOpened(task);
    setPastEvents([]);
    try {
      const next = await Api.get<StreamEvent[]>(`/api/history/${task.id}/events`, undefined, controller.signal);
      if (request === openRequest.current) setPastEvents(next);
    } catch (e) {
      if (request === openRequest.current && !controller.signal.aborted) {
        showError((e as Error).message);
      }
    } finally {
      if (openAbort.current === controller) openAbort.current = null;
    }
  }

  function saveAnnotations(id: string, value: Annotation) {
    setRows((old) => old.map((row) => (row.id === id ? {...row, ...value} : row)));
    setOpened((task) => (task && task.id === id ? {...task, ...value} : task));
    refreshTags();
  }

  const shown = rows.filter((row) => tagFilter.every((tag) => hasTag(row.tags, tag)));
  return {
    rows,
    shown,
    counts: countTags(rows),
    opened,
    pastEvents,
    tagFilter,
    setTagFilter,
    load,
    open,
    saveAnnotations,
  };
}

export type History = ReturnType<typeof useHistory>;

export function HistoryList({history}: {history: History}) {
  if (history.rows.length === 0) return <div className="empty-small">No saved tasks yet.</div>;
  if (history.shown.length === 0) return <div className="empty-small">No tasks have all selected tags.</div>;
  return (
    <div className="history-list">
      {history.shown.map((task) => (
        <button key={task.id} onClick={() => history.open(task)}>
          <Clock3 size={18} />
          <div>
            <strong>{task.instruction}</strong>
            <span>
              {new Date(task.created * 1000).toLocaleString('en-US')} · {task.model_label || task.model} ·{' '}
              {task.backend === 'fake' ? 'Simulation' : 'Live Robot'}
            </span>
            {!!task.tags?.length && (
              <div className="history-tags">
                {task.tags.map((tag) => (
                  <TagChip key={tag} tag={tag} />
                ))}
              </div>
            )}
          </div>
          <ChevronRight size={17} />
        </button>
      ))}
    </div>
  );
}
