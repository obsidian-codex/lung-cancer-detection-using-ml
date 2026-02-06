import { Menu, Search, Bell } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import { useLocation } from 'react-router-dom';

interface TopBarProps {
  onMenuToggle: () => void;
  onMobileMenuToggle: () => void;
}

const routeTitles: Record<string, string> = {
  '/dashboard': 'Dashboard',
  '/upload': 'Upload & Predict',
  '/analytics': 'Analytics',
  '/model-management': 'Model Management',
  '/settings': 'Settings',
};

export function TopBar({ onMenuToggle, onMobileMenuToggle }: TopBarProps) {
  const location = useLocation();
  const currentTitle = routeTitles[location.pathname] || 'LungDetect AI';

  return (
    <header className="h-16 border-b border-border/50 bg-card/80 backdrop-blur-xl px-6 flex items-center justify-between shadow-sm">
      <div className="flex items-center gap-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={onMobileMenuToggle}
          className="lg:hidden bg-transparent text-foreground hover:bg-muted"
        >
          <Menu className="w-5 h-5" strokeWidth={1.5} />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onMenuToggle}
          className="hidden lg:flex bg-transparent text-foreground hover:bg-muted"
        >
          <Menu className="w-5 h-5" strokeWidth={1.5} />
        </Button>
        <h2 className="text-xl font-headline font-bold text-foreground tracking-tight">
          {currentTitle}
        </h2>
      </div>

      <div className="flex items-center gap-4">
        <div className="hidden md:flex items-center relative">
          <Search className="absolute left-3 w-4 h-4 text-muted-foreground" strokeWidth={1.5} />
          <Input
            type="search"
            placeholder="Search..."
            className="pl-10 w-64 bg-background text-foreground border-border"
          />
        </div>
        
        <Button 
          variant="ghost" 
          size="icon"
          className="bg-transparent text-foreground hover:bg-muted"
        >
          <Bell className="w-5 h-5" strokeWidth={1.5} />
        </Button>
        
        <Avatar className="w-9 h-9 ring-2 ring-primary/20 ring-offset-2 ring-offset-background cursor-pointer hover:ring-primary/40 transition-all duration-300">
          <AvatarFallback className="bg-gradient-to-br from-primary to-secondary text-primary-foreground font-bold">
            KS
          </AvatarFallback>
        </Avatar>
      </div>
    </header>
  );
}
