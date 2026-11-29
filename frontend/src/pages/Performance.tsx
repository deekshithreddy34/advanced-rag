import {useQuery} from '@tanstack/react-query';
import {api} from '../api';
import {Page,ErrorBox,Loading,Json} from '../ui';
export function Performance(){const stats=useQuery({queryKey:['stats'],queryFn:api.stats,refetchInterval:10000});return <Page title="Performance" description="Live process-local cache statistics and connection pool configuration."><button className="secondary" onClick={()=>void stats.refetch()}>Refresh statistics</button><ErrorBox error={stats.error}/>{stats.isLoading&&<Loading/>}<div className="cards">{Object.entries(stats.data||{}).map(([key,value])=><div className="panel" key={key}><h2>{key.replaceAll('_',' ')}</h2><Json data={value}/></div>)}</div></Page>}
