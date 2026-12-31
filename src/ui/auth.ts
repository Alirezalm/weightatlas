/** The access token from the link that the command line prints. It is new for every start. */
import { TOKEN_HEADER } from '../core/source.ts';

/** Keeps the token for this tab and removes it from the address, where it could be copied or shown by accident. */
function takeToken(): boolean {
  const q = new URLSearchParams(location.hash.slice(1)),
    token = q.get('token');
  if (token === null) return false;
  sessionStorage.setItem('token', token);
  // The rest says what the page shows.
  q.delete('token');
  history.replaceState(null, '', q.size ? `#${q}` : location.pathname + location.search);
  return true;
}
takeToken();
// Opening a new link in a tab that already shows the app changes only the part after "#", which does not load the page.
addEventListener('hashchange', () => {
  if (takeToken()) location.reload();
});

/** Every request to the local server needs this header. */
export const auth = (): Record<string, string> => ({ [TOKEN_HEADER]: sessionStorage.getItem('token') ?? '' });
