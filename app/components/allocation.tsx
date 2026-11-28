// Stocks / bonds / real assets bar. The text labels mean colour is never the only cue.
export function Allocation({ stock, bond, real, compact = false }: { stock: number; bond: number; real: number; compact?: boolean }) {
  return (
    <>
      <div className={compact ? "bar mini-bar" : "bar"} aria-hidden="true">
        <span style={{ width: `${stock}%` }} />
        <span style={{ width: `${bond}%` }} />
        <span style={{ width: `${real}%` }} />
      </div>
      {compact ? null : (
        <ul className="legend">
          <li>
            <strong>{stock}%</strong>
            <span>
              <i className="swatch stock" />
              Stocks
            </span>
          </li>
          <li>
            <strong>{bond}%</strong>
            <span>
              <i className="swatch bond" />
              Bonds
            </span>
          </li>
          <li>
            <strong>{real}%</strong>
            <span>
              <i className="swatch real" />
              Real assets
            </span>
          </li>
        </ul>
      )}
    </>
  );
}
