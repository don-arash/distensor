import type {
  HTMLAttributes,
  ReactNode,
  TableHTMLAttributes,
  TdHTMLAttributes,
  ThHTMLAttributes,
} from 'react';

export interface TableColumn<T> {
  key: keyof T | string;
  header: string;
  width?: string;
  align?: 'left' | 'center' | 'right';
}

export interface DataTableProps<T> {
  columns: TableColumn<T>[];
  data: T[];
  renderCell?: (row: T, column: TableColumn<T>) => ReactNode;
  emptyMessage?: string;
  rowKey?: (row: T, index: number) => string;
  density?: 'compact' | 'comfortable';
  className?: string;
}

export type TableProps<T> =
  | (TableHTMLAttributes<HTMLTableElement> & { columns?: never })
  | DataTableProps<T>;

const densityStyles = {
  compact: 'py-2',
  comfortable: 'py-3',
};

const isDataTable = <T,>(props: TableProps<T>): props is DataTableProps<T> =>
  (props as DataTableProps<T>).columns !== undefined;

export function Table<T extends object>(props: TableProps<T>) {
  if (isDataTable(props)) {
    const {
      columns,
      data,
      renderCell,
      emptyMessage = 'No data available',
      rowKey,
      density = 'comfortable',
      className = '',
      ...tableProps
    } = props;

    const cellPadding = densityStyles[density];

    return (
      <div className="overflow-x-auto rounded-2xl glass-card">
        <table
          className={`min-w-full divide-y divide-white/5 ${className}`}
          {...tableProps}
        >
          <thead className="bg-black/20">
            <tr>
              {columns.map((column) => (
                <th
                  key={String(column.key)}
                  className={`px-4 ${cellPadding} text-left text-xs font-semibold text-white/60 uppercase tracking-wider ${
                    column.align === 'right'
                      ? 'text-right'
                      : column.align === 'center'
                        ? 'text-center'
                        : 'text-left'
                  }`}
                  style={column.width ? { width: column.width } : undefined}
                >
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {data.length === 0 ? (
              <tr>
                <td
                  className="px-4 py-10 text-center text-sm text-white/60"
                  colSpan={columns.length}
                >
                  {emptyMessage}
                </td>
              </tr>
            ) : (
              data.map((row: T, index: number) => (
                <tr
                  key={rowKey ? rowKey(row, index) : index}
                  className="hover:bg-white/5 transition-colors"
                >
                  {columns.map((column) => (
                    <td
                      key={String(column.key)}
                      className={`px-4 ${cellPadding} text-sm text-white ${
                        column.align === 'right'
                          ? 'text-right'
                          : column.align === 'center'
                            ? 'text-center'
                            : 'text-left'
                      }`}
                    >
                      {renderCell
                        ? renderCell(row, column)
                        : (row as Record<string, ReactNode>)[column.key as string]}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    );
  }

  const { className = '', children, ...tableProps } = props;

  return (
    <div className="overflow-x-auto rounded-2xl glass-card">
      <table
        className={`min-w-full divide-y divide-white/5 ${className}`}
        {...tableProps}
      >
        {children}
      </table>
    </div>
  );
}

export function TableHeader({
  className = '',
  children,
  ...props
}: HTMLAttributes<HTMLTableSectionElement>) {
  return (
    <thead className={`bg-black/20 ${className}`} {...props}>
      {children}
    </thead>
  );
}

export function TableBody({
  className = '',
  children,
  ...props
}: HTMLAttributes<HTMLTableSectionElement>) {
  return (
    <tbody
      className={`divide-y divide-white/5 ${className}`}
      {...props}
    >
      {children}
    </tbody>
  );
}

export function TableRow({
  className = '',
  children,
  ...props
}: HTMLAttributes<HTMLTableRowElement>) {
  return (
    <tr className={`hover:bg-white/5 ${className}`} {...props}>
      {children}
    </tr>
  );
}

export function TableHead({
  className = '',
  children,
  ...props
}: ThHTMLAttributes<HTMLTableCellElement>) {
  return (
    <th
      className={`px-4 py-3 text-left text-xs font-semibold text-white/60 uppercase tracking-wider ${className}`}
      {...props}
    >
      {children}
    </th>
  );
}

export function TableCell({
  className = '',
  children,
  ...props
}: TdHTMLAttributes<HTMLTableCellElement>) {
  return (
    <td className={`px-4 py-3 text-sm text-white ${className}`} {...props}>
      {children}
    </td>
  );
}
